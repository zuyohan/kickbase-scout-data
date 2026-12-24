"""
Per-club press & coach-statement analyzer (Gemini 2.5 Flash structured output + strong offline fallback).

With `GEMINI_API_KEY`:
- Executes at most 1 structured API call per Bundesliga club (<= 18 calls/run, polite pause between calls).
- Receives the club's exact squad roster and bundled 7-day RSS snippets + YouTube PK transcripts (<= 18,000 chars).
- Extracts both `player_press` (max 3 concise German bullets/player) AND `detected_absences`
  (fresh injuries, training absences, or suspensions to merge into `teams[team].unavailable_players`).

Without `GEMINI_API_KEY` (or on any API/quota error):
- Runs a strong club-scoped sentence extractor matching player full names and surnames across
  bundled RSS articles & YouTube PK transcripts, returning up to 3 date-sorted German bullets
  with keyword-based `POSITIVE` / `NEUTRAL` / `WARNING` sentiment classification.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.collectors.press_collector import group_articles_by_team
from src.config import CLUB_BY_SHORT, get_gemini_api_key
from src.models import (
    InjuryEntry,
    NewsArticle,
    PressItem,
    PressSentiment,
    RawPlayerStats,
    UnavailableType,
)
from src.utils.matching import (
    extract_surname,
    fuzzy_match_player,
    normalize_ascii_simple,
    normalize_name,
    player_match_key,
)
from src.utils.translations import translate_absence_reason, translate_expected_return

logger = logging.getLogger(__name__)

_MAX_CLUB_TEXT_CHARS = 18_000
_GEMINI_CALL_PAUSE_SECONDS = 1.2
_MAX_FALLBACK_BULLET_CHARS = 150

_WARNING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:verletzt\w*|fällt\s+aus|ausfall|fehlt\w*|angeschlagen|fraglich|wackelt|"
        r"muskel\w*|muskulär\w*|kreuzband\w*|syndesmose\w*|knie\w*|oberschenkel\w*|"
        r"adduktoren\w*|waden\w*|operation|zwangspause|pause\w*|pausiert|geschont|"
        r"gesperrt|rotsperre|gelbsperre|sperre|krank\w*|erkält\w*|infekt|rotation|rotiert|"
        r"belastungssteuerung|bankplatz|auf\s+der\s+bank|\bbank\b|nicht\s+im\s+kader|"
        r"kritik|sorgen|suspendiert|trainingspause|individuell|abgebrochen|kriselt)\b",
        re.IGNORECASE,
    ),
)

_POSITIVE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:wieder\s+fit|topfit|\bfit\b|comeback|zurück\s+im\s+training|trainiert\s+wieder|"
        r"mannschaftstraining|grünes\s+licht|entwarnung|startelf|gesetzt|unverzichtbar|"
        r"lobt|gelobt|sonderlob|topform|bestform|traumtor|doppelpack|dreierpack|matchwinner|"
        r"frische|schlüsselspieler|einsatzbereit|bereit|glänzt|überragt|verlängert|"
        r"führungsspieler|leistungsträger|jubel|stark\s+aufgespielt|torschütze|torjäger)\b",
        re.IGNORECASE,
    ),
)

# German dictionary/common words that are also player surnames — require stricter matching
_COMMON_WORD_SURNAMES = {
    "kurz",
    "stark",
    "jung",
    "klein",
    "gross",
    "groß",
    "lange",
    "frei",
    "weiss",
    "weiß",
    "link",
    "horn",
    "wolf",
    "koch",
    "bauer",
    "baum",
    "roth",
    "beck",
    "sauer",
    "franke",
    "kraft",
    "friedl",
    "schmidt",
    "meier",
    "mayer",
    "mueller",
    "müller",
    "becker",
    "weber",
    "wagner",
    "fischer",
    "keller",
    "krause",
    "can",
    "tor",
    "ball",
    "team",
    "spiel",
    "platz",
    "mann",
    "berg",
    "wald",
    "bach",
    "stein",
    "kopf",
    "hand",
    "fuss",
    "fuß",
    "tag",
    "zeit",
    "jahr",
    "mehr",
    "viel",
    "gut",
    "neu",
    "alt",
    "rot",
    "gelb",
    "blau",
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<!\b\d)(?<=[.!?])\s+")


# ---------------------------------------------------------------------------
# Pydantic schemas for Gemini Structured Output
# ---------------------------------------------------------------------------


class GeminiPlayerPressEntry(BaseModel):
    player_name: str
    date: str
    source: str
    sentiment: Literal["POSITIVE", "NEUTRAL", "WARNING"]
    bullet: str = Field(max_length=160)


class GeminiDetectedAbsence(BaseModel):
    player_name: str
    type: Literal["INJURED", "SUSPENDED"]
    reason: str
    expected_return: str | None = None
    source_date: str | None = None


class GeminiClubAnalysisResponse(BaseModel):
    player_press: list[GeminiPlayerPressEntry] = Field(default_factory=list)
    detected_absences: list[GeminiDetectedAbsence] = Field(default_factory=list)


@dataclass
class PressAnalysisResult:
    press_by_key: dict[str, list[PressItem]] = field(default_factory=dict)
    detected_absences: list[InjuryEntry] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    used_gemini: bool = False
    gemini_clubs_analyzed: int = 0


def classify_sentiment_deterministic(text: str) -> PressSentiment:
    """Deterministic German Bundesliga sentiment classifier (`POSITIVE`, `NEUTRAL`, `WARNING`)."""
    warn_hits = sum(len(p.findall(text)) for p in _WARNING_PATTERNS)
    pos_hits = sum(len(p.findall(text)) for p in _POSITIVE_PATTERNS)

    if warn_hits > 0 and pos_hits == 0:
        return "WARNING"
    if pos_hits > 0 and warn_hits == 0:
        return "POSITIVE"
    if warn_hits > pos_hits:
        return "WARNING"
    if pos_hits > warn_hits:
        return "POSITIVE"
    return "NEUTRAL"


def _trim_bullet(
    text: str,
    max_len: int = _MAX_FALLBACK_BULLET_CHARS,
    focus_term: str | None = None,
) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip(" \t\r\n-–—•|")
    if len(cleaned) <= max_len:
        return cleaned

    # If a long transcript chunk mentions `focus_term` beyond max_len, center the window around it
    if focus_term:
        m = re.search(re.escape(focus_term), cleaned, re.IGNORECASE)
        if m and m.end() > max_len - 8:
            half = max_len // 2
            start = max(0, m.start() - half)
            end = min(len(cleaned), start + max_len - 2)
            snippet = cleaned[start:end]
            if start > 0 and " " in snippet:
                snippet = snippet.split(" ", 1)[1]
            if end < len(cleaned) and " " in snippet:
                snippet = snippet.rsplit(" ", 1)[0]
            prefix = "…" if start > 0 else ""
            suffix = "…" if end < len(cleaned) else ""
            result = f"{prefix}{snippet.strip(' ,;:-')}{suffix}"
            if len(result) <= max_len:
                return result

    trimmed = cleaned[: max_len - 1].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return f"{trimmed}…" if trimmed else cleaned[: max_len - 1] + "…"


def _split_candidate_sentences(article: NewsArticle) -> list[str]:
    """Split article title + summary/transcript into readable sentences/segments."""
    segments: list[str] = []
    title = re.sub(r"\s+", " ", article.title).strip()
    if title:
        segments.append(title)

    summary = re.sub(r"\s+", " ", article.summary).strip()
    if not summary:
        return segments

    # Auto-generated YouTube transcripts often lack punctuation -> chunk gracefully if needed
    raw_sents = _SENTENCE_SPLIT_RE.split(summary)
    if len(raw_sents) == 1 and len(summary) > 220:
        words = summary.split(" ")
        chunk_size = 24
        for idx in range(0, len(words), chunk_size):
            chunk = " ".join(words[idx : idx + chunk_size]).strip()
            if chunk:
                segments.append(chunk)
    else:
        for sent in raw_sents:
            cleaned = sent.strip()
            if len(cleaned) >= 18:
                segments.append(cleaned)
    return segments


def _extract_raw_surname_token(player_name: str) -> str:
    parts = [p for p in re.split(r"\s+", player_name.strip()) if p]
    return parts[-1] if parts else ""


def _sentence_mentions_player(
    sentence: str,
    player_name: str,
    full_norm: str,
    full_simple: str,
    surname_norm: str,
    raw_surname: str,
    has_club_context: bool,
) -> bool:
    """
    Match a player in a German news/PK sentence:
    - Always accepts full name (German or ASCII normalized).
    - Accepts surname as a whole word within club context; for short (<=4) or common German-word
      surnames, requires exact capitalization in the source text and excludes ambiguous lowercase usage.
    """
    sent_norm = normalize_name(sentence)
    sent_simple = normalize_ascii_simple(sentence)

    if len(full_norm) >= 5 and (full_norm in sent_norm or full_simple in sent_simple):
        return True

    if not surname_norm or not has_club_context:
        return False

    is_short_or_common = len(surname_norm) <= 4 or surname_norm in _COMMON_WORD_SURNAMES
    if not is_short_or_common:
        return bool(re.search(rf"\b{re.escape(surname_norm)}\b", sent_norm))

    # Strict check for short (<=4 chars like "Kane", "Tah", "Sané") or common-word surnames ("Stark", "Jung")
    if len(surname_norm) < 3:
        return False

    # Require exact capitalized token match in original sentence (e.g. "Kane", "Sané", "Tah")
    if raw_surname and raw_surname[0].isupper():
        cap_re = re.compile(rf"(?<!\w){re.escape(raw_surname)}(?!\w)")
        if not cap_re.search(sentence):
            return False
        # For common German adjectives/nouns ("Stark", "Jung", "Kurz", "Klein", "Frei", "Lange", "Can"),
        # avoid matching as the very first word of a sentence unless accompanied by first initial or full name
        if surname_norm in _COMMON_WORD_SURNAMES:
            first_word = sentence.lstrip("\"'„«([ ").split(" ", 1)[0].strip(".,:;!?")
            if first_word == raw_surname:
                return False
            # Also require proximity to a football/player context verb or first-initial/title
            first_init = player_name.strip()[:1]
            if re.search(rf"\b{re.escape(first_init)}\.\s*{re.escape(raw_surname)}\b", sentence):
                return True
            if not re.search(
                r"\b(?:trainer|coach|spieler|stürmer|verteidiger|mittelfeld|torwart|kapitän|"
                r"startelf|bank|verletzt|gesperrt|fit|fehlt|fällt|trainiert|trifft|spielt|wechselt|"
                r"kommt|kehrt|bleibt|muss|wird|hat|ist)\b",
                sentence,
                re.IGNORECASE,
            ):
                return False
        return True

    return False


def _resolve_club_player_name(
    raw_name: str,
    club_players: list[RawPlayerStats],
) -> RawPlayerStats | None:
    """Resolve an AI-returned player name cleanly back to an exact `RawPlayerStats` in the club roster."""
    cleaned = raw_name.strip()
    if not cleaned:
        return None
    norm_g = normalize_name(cleaned)
    norm_s = normalize_ascii_simple(cleaned)

    by_norm: dict[str, RawPlayerStats] = {}
    by_simple: dict[str, RawPlayerStats] = {}
    names: list[str] = []
    by_exact: dict[str, RawPlayerStats] = {}
    for p in club_players:
        by_norm[normalize_name(p.name)] = p
        by_simple[normalize_ascii_simple(p.name)] = p
        by_exact[p.name] = p
        names.append(p.name)

    if norm_g in by_norm:
        return by_norm[norm_g]
    if norm_s in by_simple:
        return by_simple[norm_s]

    hit = fuzzy_match_player(cleaned, names, threshold=85.0)
    if hit:
        return by_exact.get(hit[0])
    return None


def parse_gemini_club_response(
    raw_json_text: str,
    club_players: list[RawPlayerStats],
    team_short: str,
    fallback_date: str = "",
) -> tuple[dict[str, list[PressItem]], list[InjuryEntry]]:
    """
    Strictly parse & validate a per-club Gemini JSON response into:
    1. `press_by_key: dict[str, list[PressItem]]` (max 3 concise German bullets/player)
    2. `detected_absences: list[InjuryEntry]` (fresh injuries/suspensions translated to German)
    """
    text = raw_json_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()

    raw_obj: Any = json.loads(text)
    if not isinstance(raw_obj, dict):
        return {}, []

    press_by_key: dict[str, list[PressItem]] = {}
    seen_bullets: dict[str, set[str]] = {}
    valid_sentiments = {"POSITIVE", "NEUTRAL", "WARNING"}

    for row in raw_obj.get("player_press") or []:
        if not isinstance(row, dict):
            continue
        p_name = str(row.get("player_name") or "").strip()
        player = _resolve_club_player_name(p_name, club_players)
        if player is None:
            continue

        date_str = str(row.get("date") or fallback_date).strip()
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", date_str):
            if re.match(r"^\d{4}-\d{2}-\d{2}$", fallback_date):
                date_str = fallback_date
            else:
                continue

        sent = str(row.get("sentiment") or "NEUTRAL").strip().upper()
        if sent not in valid_sentiments:
            sent = "NEUTRAL"

        source = str(row.get("source") or "Presse").strip() or "Presse"
        bullet = _trim_bullet(str(row.get("bullet") or ""), max_len=140)
        if not bullet:
            continue

        p_key = player_match_key(player.name, player.team_short)
        bucket = press_by_key.setdefault(p_key, [])
        norm_b = normalize_name(bullet)
        seen_for_p = seen_bullets.setdefault(p_key, set())
        if norm_b in seen_for_p or len(bucket) >= 3:
            continue
        seen_for_p.add(norm_b)
        bucket.append(
            PressItem(
                date=date_str,
                source=source,
                sentiment=sent,  # type: ignore[arg-type]
                bullet=bullet,
            )
        )

    for p_key in press_by_key:
        press_by_key[p_key].sort(key=lambda item: item.date, reverse=True)

    _RECOVERY_REASON_RE = re.compile(
        r"\b(?:wieder\s+fit|entwarnung|zurück\s+im\s+(?:mannschafts)?training|"
        r"war\s+verletzt|genesen|comeback|überstanden|trainiert\s+wieder)\b",
        re.IGNORECASE,
    )

    detected_absences: list[InjuryEntry] = []
    seen_absences: set[str] = set()
    valid_fallback_date = fallback_date if re.match(r"^\d{4}-\d{2}-\d{2}$", fallback_date or "") else None

    for row in raw_obj.get("detected_absences") or []:
        if not isinstance(row, dict):
            continue
        p_name = str(row.get("player_name") or "").strip()
        player = _resolve_club_player_name(p_name, club_players)
        resolved_name = player.name if player is not None else p_name
        if not resolved_name:
            continue

        raw_reason_text = str(row.get("reason") or "").strip()
        if raw_reason_text and _RECOVERY_REASON_RE.search(raw_reason_text):
            continue

        abs_key = player_match_key(resolved_name, team_short)
        if abs_key in seen_absences:
            continue
        seen_absences.add(abs_key)

        u_type_raw = str(row.get("type") or "INJURED").strip().upper()
        u_type: UnavailableType = "SUSPENDED" if u_type_raw == "SUSPENDED" else "INJURED"
        reason = translate_absence_reason(raw_reason_text or ("Gesperrt" if u_type == "SUSPENDED" else "Verletzt"))
        exp_raw = row.get("expected_return")
        exp_str = translate_expected_return(str(exp_raw) if exp_raw is not None else None) or "Unbekannt"

        src_date_raw = str(row.get("source_date") or "").strip()
        reported_date = (
            src_date_raw if re.match(r"^\d{4}-\d{2}-\d{2}$", src_date_raw) else valid_fallback_date
        )

        detected_absences.append(
            InjuryEntry(
                name=resolved_name,
                team_short=team_short,
                position=player.position if player is not None else None,
                status=reason,
                expected_return=exp_str,
                source="gemini-pk",
                unavailable_type=u_type,
                reported_date=reported_date,
                confirmed_by_fotmob=False,
            )
        )

    return press_by_key, detected_absences


class PressAnalyzer:
    """Per-club press & PK analyzer with optional Gemini 2.5 Flash structured output and strong fallback."""

    def __init__(self, gemini_api_key: str | None = None) -> None:
        self.gemini_api_key = gemini_api_key if gemini_api_key is not None else get_gemini_api_key()

    def analyze(
        self,
        players: list[RawPlayerStats],
        articles: list[NewsArticle],
        articles_by_team: dict[str, list[NewsArticle]] | None = None,
    ) -> PressAnalysisResult:
        warnings: list[str] = []
        if not players or not articles:
            return PressAnalysisResult(warnings=warnings)

        active_teams = {p.team_short for p in players}
        bundled = (
            articles_by_team
            if articles_by_team is not None
            else group_articles_by_team(articles, players=players, active_team_shorts=active_teams)
        )

        # Group squad players by club
        players_by_team: dict[str, list[RawPlayerStats]] = {}
        for p in players:
            players_by_team.setdefault(p.team_short, []).append(p)

        # 1. Strong club-scoped deterministic baseline (always ready as instant fallback)
        press_by_key = self._analyze_deterministic_by_club(players_by_team, bundled)
        detected_absences: list[InjuryEntry] = []
        used_gemini = False
        gemini_clubs = 0

        # 2. Optional structured AI analysis: max 1 call per Bundesliga club (<= 18 calls/run)
        if self.gemini_api_key:
            ai_press, ai_absences, gemini_clubs, ai_warnings = self._analyze_clubs_with_gemini(
                players_by_team=players_by_team,
                articles_by_team=bundled,
            )
            warnings.extend(ai_warnings)
            if gemini_clubs > 0:
                used_gemini = True
                press_by_key.update(ai_press)
                detected_absences.extend(ai_absences)
                logger.info(
                    "Gemini 2.5 Flash Vereins-Analyse erfolgreich: %d Vereine, %d Spieler mit Zitaten, "
                    "%d neu erkannte Ausfälle.",
                    gemini_clubs,
                    len(ai_press),
                    len(ai_absences),
                )
        else:
            logger.info(
                "Kein GEMINI_API_KEY gesetzt — verbesserter vereinsbasierter Presse-Fallback für %d Spieler aktiv.",
                len(press_by_key),
            )

        return PressAnalysisResult(
            press_by_key=press_by_key,
            detected_absences=detected_absences,
            warnings=warnings,
            used_gemini=used_gemini,
            gemini_clubs_analyzed=gemini_clubs,
        )

    def _analyze_deterministic_by_club(
        self,
        players_by_team: dict[str, list[RawPlayerStats]],
        articles_by_team: dict[str, list[NewsArticle]],
    ) -> dict[str, list[PressItem]]:
        """
        Club-scoped sentence-level deterministic fallback:
        Searches all RSS articles & PK transcript sentences bundled for each club for player names/surnames.
        """
        results: dict[str, list[PressItem]] = {}

        for team_short, club_players in players_by_team.items():
            club_articles = articles_by_team.get(team_short) or []
            if not club_articles:
                continue

            # Pre-split sentences per article once per club
            prepared_arts: list[tuple[NewsArticle, list[str]]] = [
                (art, _split_candidate_sentences(art))
                for art in sorted(club_articles, key=lambda a: (a.date, 1 if a.is_press_conference else 0), reverse=True)
            ]

            for player in club_players:
                full_norm = normalize_name(player.name)
                full_simple = normalize_ascii_simple(player.name)
                surname_norm = extract_surname(player.name)
                raw_surname = _extract_raw_surname_token(player.name)

                items: list[PressItem] = []
                seen_norm_bullets: set[str] = set()

                for art, sentences in prepared_arts:
                    matched_sentence: str | None = None
                    for sent in sentences:
                        if _sentence_mentions_player(
                            sentence=sent,
                            player_name=player.name,
                            full_norm=full_norm,
                            full_simple=full_simple,
                            surname_norm=surname_norm,
                            raw_surname=raw_surname,
                            has_club_context=True,
                        ):
                            matched_sentence = sent
                            break

                    if not matched_sentence:
                        continue

                    bullet = _trim_bullet(
                        matched_sentence,
                        max_len=_MAX_FALLBACK_BULLET_CHARS,
                        focus_term=raw_surname or player.name,
                    )
                    norm_b = normalize_name(bullet)
                    if not bullet or norm_b in seen_norm_bullets:
                        continue
                    seen_norm_bullets.add(norm_b)

                    # Classify sentiment primarily on the matched sentence (+ title context if neutral)
                    sentiment = classify_sentiment_deterministic(matched_sentence)
                    if sentiment == "NEUTRAL" and matched_sentence != art.title:
                        sentiment = classify_sentiment_deterministic(f"{art.title}. {matched_sentence}")

                    items.append(
                        PressItem(
                            date=art.date,
                            source=art.source,
                            sentiment=sentiment,
                            bullet=bullet,
                        )
                    )
                    if len(items) >= 3:
                        break

                if items:
                    p_key = player_match_key(player.name, player.team_short)
                    results[p_key] = items

        return results

    def _build_club_prompt_context(self, club_articles: list[NewsArticle]) -> str:
        """Assemble club articles & PK transcripts up to `_MAX_CLUB_TEXT_CHARS` (18,000 chars)."""
        chunks: list[str] = []
        used = 0
        # Prioritize press conferences & newest articles
        ordered = sorted(
            club_articles,
            key=lambda a: (1 if a.is_press_conference else 0, a.date),
            reverse=True,
        )
        for art in ordered:
            header = f"[{art.date} | {art.source}] {art.title}\n"
            body = art.summary.strip()
            block = f"{header}{body}\n\n"
            if used + len(block) > _MAX_CLUB_TEXT_CHARS:
                remaining = _MAX_CLUB_TEXT_CHARS - used
                if remaining > 220:
                    chunks.append(block[:remaining].rstrip() + "…\n")
                break
            chunks.append(block)
            used += len(block)
        return "".join(chunks).strip()

    def _analyze_clubs_with_gemini(
        self,
        players_by_team: dict[str, list[RawPlayerStats]],
        articles_by_team: dict[str, list[NewsArticle]],
    ) -> tuple[dict[str, list[PressItem]], list[InjuryEntry], int, list[str]]:
        warnings: list[str] = []
        try:
            from google import genai
            from google.genai import types
        except ImportError:
            warnings.append("google-genai nicht installiert — deterministischer Presse-Fallback aktiv.")
            return {}, [], 0, warnings

        try:
            client = genai.Client(api_key=self.gemini_api_key)
        except Exception as exc:
            warnings.append(f"Gemini Client-Init fehlgeschlagen ({exc}) — Fallback aktiv.")
            return {}, [], 0, warnings

        all_press: dict[str, list[PressItem]] = {}
        all_absences: list[InjuryEntry] = []
        clubs_ok = 0

        club_shorts = sorted(
            ts for ts in players_by_team if articles_by_team.get(ts)
        )[:18]

        for idx, team_short in enumerate(club_shorts):
            club_players = players_by_team[team_short]
            club_articles = articles_by_team.get(team_short) or []
            if not club_players or not club_articles:
                continue

            if idx > 0:
                time.sleep(_GEMINI_CALL_PAUSE_SECONDS)

            club_info = CLUB_BY_SHORT.get(team_short)
            club_name = club_info.canonical_name if club_info else club_players[0].team
            roster_names = sorted({p.name for p in club_players})
            context_text = self._build_club_prompt_context(club_articles)
            latest_date = max((a.date for a in club_articles), default="")

            prompt = (
                f"Du bist ein präziser Bundesliga-Fantasy-Scout für Kickbase.\n"
                f"Analysiere die folgenden aktuellen News und Pressekonferenz-Transkripte (letzte 7 Tage) "
                f"für den Verein **{club_name}**.\n\n"
                f"EXAKTE KADER-SPIELERLISTE (schreibe Spielernamen 100 % exakt wie in dieser Liste):\n"
                f"{json.dumps(roster_names, ensure_ascii=False)}\n\n"
                f"REGELN:\n"
                f"1. `player_press`: Erstelle für jeden in den Texten konkret erwähnten Kader-Spieler max. 3 prägnante "
                f"deutsche Stichpunkte (je max. 140 Zeichen) zu Fitness, Startelf-Aussicht, Trainer-Lob/-Kritik oder Rotation. "
                f"Erfinde KEINE Aussagen, die nicht im Text stehen.\n"
                f"   - `sentiment` MUSS exakt `POSITIVE`, `NEUTRAL` oder `WARNING` sein.\n"
                f"   - `date` im Format `YYYY-MM-DD` aus dem jeweiligen Artikel übernehmen.\n"
                f"2. `detected_absences`: Nimm einen Spieler NUR DANN auf, wenn der Text eindeutig bestätigt, "
                f"dass der Spieler AKTUELL noch verletzt oder gesperrt ist und für das nächste Pflichtspiel "
                f"auszufallen droht (`type`: `INJURED` oder `SUSPENDED`, `reason` auf Deutsch, "
                f"`expected_return` auf Deutsch oder `null`, `source_date`: `YYYY-MM-DD` des Artikels).\n"
                f"   - STRIKTES VERBOT (NIEMALS in `detected_absences` aufnehmen): Vergangenheitsform "
                f"('war verletzt', 'hatte Probleme', 'wurde von Verletzungen ausgebremst', 'überstanden'), "
                f"Rückkehrer ('ist zurück im Mannschaftstraining', 'trainiert wieder', 'gibt Entwarnung', "
                f"'wieder fit', 'Comeback') sowie fitte Spieler, die im Artikel nur neben verletzten Teamkollegen erwähnt werden!\n\n"
                f"QUELLTEXTE ({club_name}):\n{context_text}"
            )

            try:
                response = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=GeminiClubAnalysisResponse,
                        temperature=0.15,
                    ),
                )
                raw_text = (response.text or "").strip()
                if not raw_text:
                    continue

                club_press, club_absences = parse_gemini_club_response(
                    raw_json_text=raw_text,
                    club_players=club_players,
                    team_short=team_short,
                    fallback_date=latest_date,
                )
                all_press.update(club_press)
                all_absences.extend(club_absences)
                clubs_ok += 1
            except Exception as exc:
                msg = f"Gemini Analyse für {club_name} fehlgeschlagen ({exc}) — Fallback aktiv."
                logger.warning(msg)
                warnings.append(msg)

        return all_press, all_absences, clubs_ok, warnings
