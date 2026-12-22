"""
Press & coach-statement analyzer.

- Maps collected German RSS articles and YouTube PK transcripts to individual Bundesliga players.
- If `GEMINI_API_KEY` is configured, generates concise German scouting bullets & sentiments
  via Google Gemini (`gemini-2.5-flash`) in rate-limit-friendly batches.
- Without an API key (or on any API/quota error), automatically falls back to a deterministic
  German football keyword classifier — zero keys required.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from src.config import CLUB_BY_SHORT, get_gemini_api_key
from src.models import NewsArticle, PressItem, PressSentiment, RawPlayerStats
from src.utils.matching import (
    extract_surname,
    normalize_ascii_simple,
    normalize_name,
    player_match_key,
)

logger = logging.getLogger(__name__)

_WARNING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:verletzt|fällt\s+aus|ausfall|angeschlagen|fraglich|wackelt|muskel\w*|kreuzband\w*|"
        r"syndesmose\w*|knie\w*|oberschenkel\w*|adduktoren\w*|waden\w*|operation|zwangspause|"
        r"gesperrt|rotsperre|gelbsperre|krank|erkält\w*|infekt|rotation|belastungssteuerung|"
        r"bankplatz|auf der bank|nicht im kader|kritik|sorgen|leih-?abbruch|suspendiert|"
        r"abgang|abschied|geschwächt|trainingspause|individuell)\b",
        re.IGNORECASE,
    ),
)

_POSITIVE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:wieder fit|topfit|comeback|zurück im training|mannschaftstraining|grünes licht|"
        r"entwarnung|startelf|gesetzt|unverzichtbar|lobt|sonderlob|topform|bestform|traumtor|"
        r"doppelpack|dreierpack|matchwinner|frische|geschont|schlüsselspieler|bereit|"
        r"glänzt|überragt|verlängert|führungsspieler|leistungsträger|jubel)\b",
        re.IGNORECASE,
    ),
)

_AMBIGUOUS_SURNAMES = {
    "koch",
    "jung",
    "stark",
    "gross",
    "brandt",
    "wolf",
    "bauer",
    "weiss",
    "klein",
    "lange",
    "baum",
    "meier",
    "mayer",
    "mueller",
    "schmidt",
    "becker",
    "weber",
    "wagner",
    "fischer",
    "keller",
    "krause",
    "kurz",
    "roth",
    "beck",
    "horn",
    "link",
    "frei",
    "sauer",
    "franke",
}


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


def _article_mentions_club(text_norm: str, team_short: str) -> bool:
    club = CLUB_BY_SHORT.get(team_short)
    if not club:
        return False
    for alias in (club.canonical_name, club.short_code, *club.aliases):
        a_norm = normalize_name(alias)
        if len(a_norm) >= 4 and a_norm in text_norm:
            return True
    return False


def _make_clean_bullet(article: NewsArticle, player_name: str) -> str:
    """Build a crisp <= 200 char German bullet from headline + relevant sentence."""
    title = re.sub(r"\s+", " ", article.title).strip()
    summary = re.sub(r"\s+", " ", article.summary).strip()

    if article.is_press_conference and summary:
        # Extract the sentence mentioning the player from PK transcript
        surname = extract_surname(player_name)
        sentences = re.split(r"(?<=[.!?])\s+", summary)
        for sent in sentences:
            if surname and surname in normalize_name(sent):
                candidate = sent.strip()
                if 25 <= len(candidate) <= 210:
                    return candidate
                if len(candidate) > 210:
                    return candidate[:207].rstrip() + "…"

    if summary and len(title) < 95:
        first_sentence = re.split(r"(?<=[.!?])\s+", summary)[0].strip()
        if first_sentence and normalize_name(first_sentence) != normalize_name(title):
            combined = f"{title} — {first_sentence}"
            if len(combined) <= 210:
                return combined
            return combined[:207].rstrip() + "…"

    return title[:207].rstrip() + "…" if len(title) > 210 else title


class PressAnalyzer:
    """Matches press/news items to Bundesliga players and summarizes sentiment."""

    def __init__(self, gemini_api_key: str | None = None) -> None:
        self.gemini_api_key = gemini_api_key if gemini_api_key is not None else get_gemini_api_key()

    def analyze(
        self,
        players: list[RawPlayerStats],
        articles: list[NewsArticle],
    ) -> tuple[dict[str, list[PressItem]], list[str]]:
        warnings: list[str] = []
        matched_articles = self._match_articles_to_players(players, articles)

        if not matched_articles:
            return {}, warnings

        # Deterministic baseline for every matched player (instant fallback ready)
        results: dict[str, list[PressItem]] = {
            p_key: self._analyze_deterministic(p_name, p_articles)
            for p_key, (p_name, p_articles) in matched_articles.items()
        }

        # Optional AI enhancement with Google Gemini 2.5 Flash
        if self.gemini_api_key:
            try:
                ai_results = self._analyze_with_gemini(matched_articles)
                results.update(ai_results)
                logger.info(
                    "Gemini 2.5 Flash Presseanalyse erfolgreich für %d Spieler.",
                    len(ai_results),
                )
            except Exception as exc:
                msg = f"Gemini API-Analyse fehlgeschlagen ({exc}) — deterministischer Fallback aktiv."
                logger.warning(msg)
                warnings.append(msg)
        else:
            logger.info(
                "Kein GEMINI_API_KEY gesetzt — deterministische Presseanalyse für %d Spieler genutzt.",
                len(results),
            )

        return results, warnings

    def _match_articles_to_players(
        self,
        players: list[RawPlayerStats],
        articles: list[NewsArticle],
    ) -> dict[str, tuple[str, list[NewsArticle]]]:
        """Return mapping `player_key -> (player_name, matched_articles[:4])`."""
        prepared_articles: list[tuple[NewsArticle, str, str]] = []
        for art in articles:
            combined = f"{art.title}. {art.summary}"
            prepared_articles.append(
                (art, normalize_name(combined), normalize_ascii_simple(combined))
            )

        matched: dict[str, tuple[str, list[NewsArticle]]] = {}
        for player in players:
            full_norm = normalize_name(player.name)
            full_simple = normalize_ascii_simple(player.name)
            surname = extract_surname(player.name)
            surname_re = (
                re.compile(rf"\b{re.escape(surname)}\b")
                if len(surname) >= 5 and surname not in _AMBIGUOUS_SURNAMES
                else None
            )

            hits: list[NewsArticle] = []
            for art, text_norm, text_simple in prepared_articles:
                is_hit = False
                if len(full_norm) >= 5 and (full_norm in text_norm or full_simple in text_simple):
                    is_hit = True
                elif surname_re and surname_re.search(text_norm):
                    if art.team_short_hint == player.team_short or _article_mentions_club(
                        text_norm, player.team_short
                    ):
                        is_hit = True

                if is_hit:
                    hits.append(art)
                    if len(hits) >= 4:
                        break

            if hits:
                p_key = player_match_key(player.name, player.team_short)
                matched[p_key] = (player.name, hits)

        return matched

    def _analyze_deterministic(
        self,
        player_name: str,
        articles: list[NewsArticle],
    ) -> list[PressItem]:
        items: list[PressItem] = []
        seen: set[str] = set()
        for art in sorted(articles, key=lambda a: a.date, reverse=True):
            bullet = _make_clean_bullet(art, player_name)
            norm_b = normalize_name(bullet)
            if not bullet or norm_b in seen:
                continue
            seen.add(norm_b)
            sentiment = classify_sentiment_deterministic(f"{art.title}. {art.summary}")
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
        return items

    def _analyze_with_gemini(
        self,
        matched_articles: dict[str, tuple[str, list[NewsArticle]]],
    ) -> dict[str, list[PressItem]]:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.gemini_api_key)
        all_entries = list(matched_articles.items())
        # Cap to 48 players per run (4 batched calls of 12) to stay well within free-tier RPM/RPD
        all_entries = all_entries[:48]
        batch_size = 12
        enhanced: dict[str, list[PressItem]] = {}

        for start in range(0, len(all_entries), batch_size):
            batch = all_entries[start : start + batch_size]
            payload_items = []
            for p_key, (p_name, arts) in batch:
                payload_items.append(
                    {
                        "key": p_key,
                        "player": p_name,
                        "articles": [
                            {
                                "date": a.date,
                                "source": a.source,
                                "text": f"{a.title}. {a.summary[:320]}",
                            }
                            for a in arts[:3]
                        ],
                    }
                )

            prompt = (
                "Du bist ein präziser Bundesliga-Fantasy-Analyst für Kickbase.\n"
                "Erstelle für jeden Spieler im JSON-Input maximal 3 ultrakurze deutsche Stichpunkte "
                "(je max. 140 Zeichen) aus den beigefügten News/PK-Ausschnitten.\n"
                "Fokus: Startelf-Chancen, Fitness/Verletzungen, Rotation/Schonung, Trainer-Lob oder Kritik.\n"
                "Sentiment MUSS exakt einer dieser Werte sein: POSITIVE, NEUTRAL, WARNING.\n"
                "Antworte AUSSCHLIESSLICH mit gültigem JSON-Array im Format:\n"
                '[{"key":"...","press":[{"date":"YYYY-MM-DD","source":"...","sentiment":"POSITIVE|NEUTRAL|WARNING","bullet":"..."}]}]\n\n'
                f"INPUT:\n{json.dumps(payload_items, ensure_ascii=False)}"
            )

            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.2,
                ),
            )

            raw_text = (response.text or "").strip()
            if raw_text.startswith("```"):
                raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.DOTALL).strip()

            parsed: Any = json.loads(raw_text)
            if not isinstance(parsed, list):
                continue

            valid_sentiments = {"POSITIVE", "NEUTRAL", "WARNING"}
            for row in parsed:
                if not isinstance(row, dict):
                    continue
                p_key = str(row.get("key") or "")
                raw_press = row.get("press")
                if not p_key or not isinstance(raw_press, list):
                    continue
                validated: list[PressItem] = []
                for entry in raw_press[:3]:
                    if not isinstance(entry, dict):
                        continue
                    sent = str(entry.get("sentiment") or "NEUTRAL").upper()
                    if sent not in valid_sentiments:
                        sent = "NEUTRAL"
                    date_str = str(entry.get("date") or "")
                    if not re.match(r"^\d{4}-\d{2}-\d{2}$", date_str):
                        continue
                    bullet = str(entry.get("bullet") or "").strip()
                    source = str(entry.get("source") or "News").strip()
                    if bullet:
                        validated.append(
                            PressItem(
                                date=date_str,
                                source=source,
                                sentiment=sent,  # type: ignore[arg-type]
                                bullet=bullet[:220],
                            )
                        )
                if validated:
                    enhanced[p_key] = validated

        return enhanced
