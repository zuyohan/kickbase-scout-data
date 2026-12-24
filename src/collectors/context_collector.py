"""
Squad context collector:
- Detects injured/suspended players from structured stats, German RSS/PK articles, and optional `data/manual_overrides.json`.
- Maps injured positional competitors onto healthy teammates of the same club & position.
- Loads manual Kickbase IDs, set-piece takers, and optional market values.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from src.config import CLUB_BY_SHORT, MANUAL_OVERRIDES_PATH
from src.models import (
    InjuredCompetitor,
    InjuryEntry,
    NewsArticle,
    Position,
    RawPlayerStats,
    ScheduleBundle,
    UnavailableType,
)
from src.processors.injury_prognosis import is_return_date_expired
from src.utils.matching import (
    extract_surname,
    normalize_ascii_simple,
    normalize_name,
    player_match_key,
    resolve_team,
)
from src.utils.translations import translate_absence_reason, translate_expected_return

logger = logging.getLogger(__name__)

_PAST_OR_COMEBACK_RE = re.compile(
    r"\b(?:"
    r"wieder\s+fit|topfit|comeback|zurück\s+im\s+(?:mannschafts)?training|trainiert\s+wieder|"
    r"gibt\s+entwarnung|entwarnung|grünes\s+licht|überstanden|genesen|auskuriert|"
    r"war\s+(?:lange\s+)?verletzt|waren\s+verletzt|hatte\s+(?:körperliche\s+)?probleme|"
    r"wurde(?:n)?\s+(?:auch\s+schon\s+)?[^.!?]{0,80}(?:von\s+verletzungen|verletzungsbedingt)\s+ausgebremst|"
    r"bereits\s+von\s+verletzungen|verletzung(?:en)?\s+ausgebremst|"
    r"nach\s+(?:seiner|langer|monatelanger|wochenlanger|überstandener)\s+(?:verletzung|pause|zwangspause)|"
    r"steht\s+wieder\s+(?:zur\s+verfügung|im\s+kader)|"
    r"kehrte?\s+zurück|feierte?\s+(?:sein\s+)?comeback"
    r")\b",
    re.IGNORECASE,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<!\b\d)(?<=[.!?])\s+")
_CLAUSE_SPLIT_RE = re.compile(r"\s*(?:;|\b(?:und|aber|während|jedoch|doch)\b)\s*", re.IGNORECASE)
_MAX_RSS_ABSENCE_AGE_DAYS = 5

_INJURY_PATTERNS: tuple[tuple[re.Pattern[str], str, UnavailableType], ...] = (
    (re.compile(r"\bgelb-?rot(?:-?sperre|\s+gesperrt)\b", re.IGNORECASE), "Gelb-Rot-Sperre", "SUSPENDED"),
    (re.compile(r"\bgelbsperre|5\.\s*gelbe(?:\s+karte)?|fünfte\s+gelbe\b", re.IGNORECASE), "Gelbsperre (5. Gelbe)", "SUSPENDED"),
    (re.compile(r"\brotsperre|rot-?sperre|nach\s+rot(?:er\s+karte)?\s+gesperrt\b", re.IGNORECASE), "Rotsperre", "SUSPENDED"),
    (re.compile(r"\bgesperrt|spiel(?:e)?\s+sperre\b", re.IGNORECASE), "Gesperrt", "SUSPENDED"),
    (re.compile(r"\bkreuzband(?:riss)?\b", re.IGNORECASE), "Verletzt (Kreuzband)", "INJURED"),
    (re.compile(r"\bsyndesmose\w*\b", re.IGNORECASE), "Verletzt (Syndesmose)", "INJURED"),
    (re.compile(r"\bmuskelfaserriss\b", re.IGNORECASE), "Verletzt (Muskelfaserriss)", "INJURED"),
    (re.compile(r"\bmuskelverletzung|muskulär\w*\b", re.IGNORECASE), "Verletzt (Muskelverletzung)", "INJURED"),
    (re.compile(r"\badduktoren\w*\b", re.IGNORECASE), "Verletzt (Adduktoren)", "INJURED"),
    (re.compile(r"\boberschenkel\w*\b", re.IGNORECASE), "Verletzt (Oberschenkel)", "INJURED"),
    (re.compile(r"\bknie(?:verletzung|probleme)?\b", re.IGNORECASE), "Verletzt (Knie)", "INJURED"),
    (re.compile(r"\bwade(?:nverletzung|nprobleme)?\b", re.IGNORECASE), "Verletzt (Wade)", "INJURED"),
    (re.compile(r"\bsprunggelenk\w*\b", re.IGNORECASE), "Verletzt (Sprunggelenk)", "INJURED"),
    (re.compile(r"\berkältet|erkältung|infekt|krank\b", re.IGNORECASE), "Krank / Infekt", "INJURED"),
    (re.compile(r"\bfällt\s+(?:aus|lange\s+aus)|verletzt|ausfall|operation\b", re.IGNORECASE), "Verletzt", "INJURED"),
)

_RETURN_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsaisonaus|rest der saison\b", re.IGNORECASE), "Saisonaus"),
    (re.compile(r"\bmehrere monate|monatelang\b", re.IGNORECASE), "Mehrere Monate"),
    (re.compile(r"\bmehrere wochen|wochenlang\b", re.IGNORECASE), "Mehrere Wochen"),
    (re.compile(r"\banfang\s+(januar|februar|märz|april|mai|august|september|oktober|november|dezember)\b", re.IGNORECASE), "Anfang {0}"),
    (re.compile(r"\bmitte\s+(januar|februar|märz|april|mai|august|september|oktober|november|dezember)\b", re.IGNORECASE), "Mitte {0}"),
    (re.compile(r"\bende\s+(januar|februar|märz|april|mai|august|september|oktober|november|dezember)\b", re.IGNORECASE), "Ende {0}"),
    (re.compile(r"\bnächste woche|kommende woche\b", re.IGNORECASE), "Nächste Woche"),
    (re.compile(r"\bkurzfristig|wenige tage\b", re.IGNORECASE), "Kurzfristig"),
)

# Common short German surnames that require full name or club confirmation in news text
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
}


@dataclass
class ManualOverrides:
    kickbase_ids: dict[str, str] = field(default_factory=dict)
    injured_players: list[InjuryEntry] = field(default_factory=list)
    set_piece_takers: set[str] = field(default_factory=set)
    market_values_mio: dict[str, float] = field(default_factory=dict)


@dataclass
class ContextBundle:
    overrides: ManualOverrides
    self_injured_keys: set[str] = field(default_factory=set)
    injured_competitors_by_player_key: dict[str, list[InjuredCompetitor]] = field(default_factory=dict)
    unavailable_by_team: dict[str, list[InjuryEntry]] = field(default_factory=dict)
    discarded_stale_injuries: list[str] = field(default_factory=list)


def classify_unavailable_type(status_text: str) -> UnavailableType:
    low = status_text.strip().lower()
    if any(tok in low for tok in ("sperre", "gesperrt", "susp", "yellow card", "red card")):
        return "SUSPENDED"
    return "INJURED"


def load_manual_overrides(path: Path = MANUAL_OVERRIDES_PATH) -> ManualOverrides:
    if not path.exists():
        return ManualOverrides()
    try:
        raw: Any = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return ManualOverrides()

        kb_ids: dict[str, str] = {}
        for k, v in (raw.get("kickbase_ids") or {}).items():
            if isinstance(k, str) and v is not None and str(v).strip():
                kb_ids[normalize_ascii_simple(k)] = str(v).strip()

        set_pieces: set[str] = set()
        for name in raw.get("set_piece_takers") or []:
            if isinstance(name, str) and name.strip():
                set_pieces.add(normalize_ascii_simple(name))

        mv_map: dict[str, float] = {}
        for k, v in (raw.get("market_values_mio") or {}).items():
            if isinstance(k, str) and isinstance(v, (int, float)) and v > 0:
                mv_map[normalize_ascii_simple(k)] = float(v)

        manual_injuries: list[InjuryEntry] = []
        for entry in raw.get("injured_players") or []:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name") or "").strip()
            if not name:
                continue
            _, team_short = resolve_team(str(entry.get("team") or entry.get("team_short") or ""))
            pos_raw = str(entry.get("position") or "").upper()
            if pos_raw == "MF":
                pos_raw = "MID"
            elif pos_raw == "FW":
                pos_raw = "FWD"
            pos: Position | None = pos_raw if pos_raw in ("GK", "DEF", "MID", "FWD") else None  # type: ignore[assignment]
            raw_status = str(entry.get("status") or "Verletzt")
            raw_type = str(entry.get("type") or "").strip().upper()
            u_type: UnavailableType = (
                raw_type if raw_type in ("INJURED", "SUSPENDED") else classify_unavailable_type(raw_status)
            )  # type: ignore[assignment]
            manual_injuries.append(
                InjuryEntry(
                    name=name,
                    team_short=team_short,
                    position=pos,
                    status=raw_status,
                    expected_return=str(entry.get("expected_return") or "Unbekannt"),
                    source="manual",
                    unavailable_type=u_type,
                )
            )

        return ManualOverrides(
            kickbase_ids=kb_ids,
            injured_players=manual_injuries,
            set_piece_takers=set_pieces,
            market_values_mio=mv_map,
        )
    except Exception as exc:
        logger.warning("manual_overrides.json konnte nicht gelesen werden (%s) — ignoriert.", exc)
        return ManualOverrides()


def _detect_injury_status(text: str) -> tuple[str, UnavailableType] | None:
    for pattern, label, u_type in _INJURY_PATTERNS:
        if pattern.search(text):
            return label, u_type
    return None


def _detect_expected_return(text: str) -> str:
    for pattern, template in _RETURN_PATTERNS:
        m = pattern.search(text)
        if m:
            if m.groups():
                return template.format(m.group(1).capitalize())
            return template
    return "Unbekannt"


def _article_mentions_club(text_norm: str, team_short: str) -> bool:
    club = CLUB_BY_SHORT.get(team_short)
    if not club:
        return False
    for alias in (club.canonical_name, club.short_code, *club.aliases):
        a_norm = normalize_name(alias)
        if len(a_norm) >= 4 and a_norm in text_norm:
            return True
    return False


def _parse_iso_date(raw: str | None) -> date | None:
    if not raw or len(raw) < 10:
        return None
    try:
        return date.fromisoformat(raw[:10])
    except ValueError:
        return None


def _split_article_sentences(article: NewsArticle) -> list[str]:
    sentences: list[str] = []
    title = re.sub(r"\s+", " ", article.title).strip()
    if title:
        sentences.append(title)
    summary = re.sub(r"\s+", " ", article.summary).strip()
    if summary:
        for sent in _SENTENCE_SPLIT_RE.split(summary):
            cleaned = sent.strip()
            if cleaned:
                sentences.append(cleaned)
    return sentences


def _player_mentioned_in_text(
    p: RawPlayerStats,
    text_norm: str,
    text_simple: str,
    has_club_context: bool,
) -> bool:
    full_norm = normalize_name(p.name)
    full_simple = normalize_ascii_simple(p.name)
    surname = extract_surname(p.name)

    if len(full_norm) >= 5 and (full_norm in text_norm or full_simple in text_simple):
        return True
    if (
        has_club_context
        and len(surname) >= 5
        and surname not in _AMBIGUOUS_SURNAMES
        and re.search(rf"\b{re.escape(surname)}\b", text_norm)
    ):
        return True
    return False


class ContextCollector:
    """Builds injury/suspension context and maps injured competitors per player."""

    def __init__(self, overrides_path: Path = MANUAL_OVERRIDES_PATH) -> None:
        self.overrides_path = overrides_path

    def collect(
        self,
        players: list[RawPlayerStats],
        articles: list[NewsArticle],
        extra_absences: list[InjuryEntry] | None = None,
        schedule: ScheduleBundle | None = None,
        ref_date: date | None = None,
    ) -> ContextBundle:
        active_ref_date = ref_date or datetime.now(timezone.utc).date()
        overrides = load_manual_overrides(self.overrides_path)
        injuries_by_key: dict[str, InjuryEntry] = {}
        discarded_stale: list[str] = []

        player_by_key: dict[str, RawPlayerStats] = {
            player_match_key(p.name, p.team_short): p for p in players
        }

        # 1. Structured injuries & suspensions from FotMob / ESPN live player data
        for p in players:
            key = player_match_key(p.name, p.team_short)
            if p.suspension_status:
                injuries_by_key[key] = InjuryEntry(
                    name=p.name,
                    team_short=p.team_short,
                    position=p.position,
                    status=translate_absence_reason(p.suspension_status),
                    expected_return=translate_expected_return(p.injury_return or "Nächstes Spiel") or "Nächstes Spiel",
                    source=p.data_source,
                    unavailable_type="SUSPENDED",
                    reported_date=p.injury_reported_date,
                    confirmed_by_fotmob=p.injury_confirmed_by_fotmob,
                )
            elif p.injury_status:
                translated_status = translate_absence_reason(p.injury_status)
                injuries_by_key[key] = InjuryEntry(
                    name=p.name,
                    team_short=p.team_short,
                    position=p.position,
                    status=translated_status,
                    expected_return=translate_expected_return(p.injury_return) or "Unbekannt",
                    source=p.data_source,
                    unavailable_type=classify_unavailable_type(translated_status),
                    reported_date=p.injury_reported_date,
                    confirmed_by_fotmob=p.injury_confirmed_by_fotmob,
                )

        # 2. RSS / Press Conference injury & suspension extraction (strictly <= 5 days & sentence-scoped!)
        for art in articles:
            art_date = _parse_iso_date(art.date)
            if art_date is not None and (active_ref_date - art_date).days > _MAX_RSS_ABSENCE_AGE_DAYS:
                continue

            art_teams = set(art.team_short_hints)
            if art.team_short_hint:
                art_teams.add(art.team_short_hint)

            full_art_norm = normalize_name(f"{art.title}. {art.summary}")
            sentences = _split_article_sentences(art)

            for sentence in sentences:
                sent_detected = _detect_injury_status(sentence)
                if not sent_detected:
                    continue
                sent_status, sent_u_type = sent_detected

                # Ignore past-tense & comeback sentences ("war verletzt", "zurück im Mannschaftstraining", "wieder fit", etc.)
                if sent_u_type == "INJURED" and _PAST_OR_COMEBACK_RE.search(sentence):
                    continue

                sent_norm = normalize_name(sentence)
                sent_simple = normalize_ascii_simple(sentence)
                clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip()]

                for p in players:
                    has_club_ctx = p.team_short in art_teams or _article_mentions_club(full_art_norm, p.team_short)
                    if not _player_mentioned_in_text(p, sent_norm, sent_simple, has_club_ctx):
                        continue

                    # Clause-level precision: avoid assigning another player's injury (e.g. Kreuzband)
                    # or flagging a fit scorer mentioned in an adjacent clause of the same sentence!
                    chosen_status = sent_status
                    chosen_u_type = sent_u_type
                    chosen_return_scope = sentence
                    if len(clauses) > 1:
                        player_clauses = [
                            c
                            for c in clauses
                            if _player_mentioned_in_text(
                                p, normalize_name(c), normalize_ascii_simple(c), has_club_ctx
                            )
                        ]
                        if player_clauses:
                            own_clause = " ".join(player_clauses)
                            own_detected = _detect_injury_status(own_clause)
                            if own_detected is not None:
                                chosen_status, chosen_u_type = own_detected
                                chosen_return_scope = own_clause
                                if chosen_u_type == "INJURED" and _PAST_OR_COMEBACK_RE.search(own_clause):
                                    continue
                            else:
                                # Other clause has the injury keyword — only accept if the player's clause
                                # is a short subject continuation, NOT a separate action/match clause
                                if re.search(
                                    r"\b(?:traf|schoss|erzielte|schraubt\w*|verliert|schickt|vorbereitete|spielte|startete|gewann|siegte|lobt\w*)\b",
                                    own_clause,
                                    re.IGNORECASE,
                                ):
                                    continue
                                # If another clause explicitly names a DIFFERENT injury without mentioning this player, skip
                                if len(own_clause.split()) >= 5:
                                    continue

                    expected_return = _detect_expected_return(chosen_return_scope)
                    key = player_match_key(p.name, p.team_short)
                    existing_entry = injuries_by_key.get(key)
                    if existing_entry is None or (
                        chosen_u_type == "SUSPENDED" and existing_entry.unavailable_type != "SUSPENDED"
                    ):
                        injuries_by_key[key] = InjuryEntry(
                            name=p.name,
                            team_short=p.team_short,
                            position=p.position,
                            status=translate_absence_reason(chosen_status),
                            expected_return=translate_expected_return(expected_return) or "Unbekannt",
                            source=art.source,
                            unavailable_type=chosen_u_type,
                            reported_date=art.date if art_date is not None else None,
                            confirmed_by_fotmob=existing_entry.confirmed_by_fotmob if existing_entry else False,
                        )
                    elif existing_entry is not None and art_date is not None:
                        # Refresh reported_date if a newer article re-confirms an existing absence
                        prev_dt = _parse_iso_date(existing_entry.reported_date)
                        if prev_dt is None or art_date > prev_dt:
                            existing_entry.reported_date = art.date

        # 2b. Freshly detected absences from AI PressAnalyzer (Gemini) — enforce <= 5 days unless FotMob-confirmed
        if extra_absences:
            for extra in extra_absences:
                key = player_match_key(extra.name, extra.team_short)
                existing_entry = injuries_by_key.get(key)

                extra_dt = _parse_iso_date(extra.reported_date)
                if (
                    extra_dt is not None
                    and (active_ref_date - extra_dt).days > _MAX_RSS_ABSENCE_AGE_DAYS
                    and not (existing_entry and existing_entry.confirmed_by_fotmob)
                ):
                    discarded_stale.append(
                        f"{extra.name} ({extra.team_short}): Gemini-Meldung vom {extra.reported_date} "
                        f"(> {_MAX_RSS_ABSENCE_AGE_DAYS} Tage alt, nicht von FotMob bestätigt) ignoriert."
                    )
                    continue

                if extra.unavailable_type == "INJURED" and _PAST_OR_COMEBACK_RE.search(extra.status):
                    discarded_stale.append(
                        f"{extra.name} ({extra.team_short}): Vergangenheits-/Comeback-Meldung '{extra.status}' verworfen."
                    )
                    continue

                pos = extra.position
                if pos is None:
                    matched_p = player_by_key.get(key)
                    if matched_p is not None:
                        pos = matched_p.position
                translated_status = translate_absence_reason(extra.status)
                translated_ret = translate_expected_return(extra.expected_return) or "Unbekannt"

                if existing_entry is None:
                    injuries_by_key[key] = InjuryEntry(
                        name=extra.name,
                        team_short=extra.team_short,
                        position=pos,
                        status=translated_status,
                        expected_return=translated_ret,
                        source=extra.source,
                        unavailable_type=extra.unavailable_type,
                        reported_date=extra.reported_date,
                        confirmed_by_fotmob=False,
                    )
                else:
                    winner_type = (
                        "SUSPENDED"
                        if (existing_entry.unavailable_type == "SUSPENDED" or extra.unavailable_type == "SUSPENDED")
                        else "INJURED"
                    )
                    winner_status = (
                        translated_status
                        if (
                            existing_entry.status.lower() in {"verletzt", "gesperrt"}
                            or (extra.unavailable_type == "SUSPENDED" and existing_entry.unavailable_type != "SUSPENDED")
                        )
                        else existing_entry.status
                    )
                    winner_ret = (
                        translated_ret
                        if existing_entry.expected_return.lower() in {"unbekannt", ""}
                        else existing_entry.expected_return
                    )
                    prev_dt = _parse_iso_date(existing_entry.reported_date)
                    newest_date = existing_entry.reported_date
                    if extra_dt is not None and (prev_dt is None or extra_dt > prev_dt):
                        newest_date = extra.reported_date

                    injuries_by_key[key] = InjuryEntry(
                        name=existing_entry.name,
                        team_short=existing_entry.team_short,
                        position=existing_entry.position or pos,
                        status=winner_status,
                        expected_return=winner_ret,
                        source=existing_entry.source,
                        unavailable_type=winner_type,
                        reported_date=newest_date,
                        confirmed_by_fotmob=existing_entry.confirmed_by_fotmob,
                    )

        # 3. Manual overrides (highest priority)
        for manual in overrides.injured_players:
            key = player_match_key(manual.name, manual.team_short)
            pos = manual.position
            if pos is None:
                matched_p = player_by_key.get(key)
                if matched_p is not None:
                    pos = matched_p.position
            injuries_by_key[key] = InjuryEntry(
                name=manual.name,
                team_short=manual.team_short,
                position=pos,
                status=translate_absence_reason(manual.status),
                expected_return=translate_expected_return(manual.expected_return) or "Unbekannt",
                source="manual",
                unavailable_type=manual.unavailable_type,
                reported_date=active_ref_date.isoformat(),
                confirmed_by_fotmob=False,
            )

        # 4. Self-Healing Stale-Injury Validation Pass (non-manual INJURED entries)
        stale_keys_to_remove: list[str] = []
        for key, entry in injuries_by_key.items():
            if entry.source == "manual" or entry.unavailable_type == "SUSPENDED":
                continue

            rep_date = _parse_iso_date(entry.reported_date)

            # Filter A: Expired `expected_return` (> 7 days in the past without fresh <= 3-day confirmation)
            has_fresh_confirmation = rep_date is not None and (active_ref_date - rep_date).days <= 3
            if is_return_date_expired(entry.expected_return, active_ref_date, grace_days=7) and not has_fresh_confirmation:
                stale_keys_to_remove.append(key)
                discarded_stale.append(
                    f"{entry.name} ({entry.team_short}): '{entry.status}' ({entry.source}) entfernt — "
                    f"Rückkehrdatum '{entry.expected_return}' liegt >7 Tage zurück."
                )
                continue

            # Filter B: Last-Match Crosscheck (most important self-healing fix!)
            # If the player actually played (> 0 min) in his club's most recent competitive match AND there is
            # NO newer injury report dated strictly AFTER that match -> automatically discard as stale (FIT).
            p = player_by_key.get(key)
            if p is not None and schedule is not None:
                last_club_fx = schedule.last_match_by_team.get(entry.team_short)
                if last_club_fx is not None:
                    team_last_dt = _parse_iso_date(last_club_fx.date)
                    played_dates = [
                        dt
                        for app in p.recent_appearances
                        if app.minutes_played > 0 and (dt := _parse_iso_date(app.date)) is not None
                    ]
                    last_played_dt = max(played_dates) if played_dates else None
                    if (
                        team_last_dt is not None
                        and last_played_dt is not None
                        and last_played_dt >= team_last_dt
                    ):
                        has_post_match_report = rep_date is not None and rep_date > team_last_dt
                        if not has_post_match_report:
                            stale_keys_to_remove.append(key)
                            discarded_stale.append(
                                f"{entry.name} ({entry.team_short}): '{entry.status}' ({entry.source}) verworfen — "
                                f"spielte am {last_played_dt.isoformat()} im letzten Pflichtspiel (keine neuere Meldung danach)."
                            )
                            continue

        for stale_key in stale_keys_to_remove:
            injuries_by_key.pop(stale_key, None)

        if discarded_stale:
            logger.info(
                "Selbstheilungs-Filter: %d veraltete/unplausible Verletzungsmeldungen bereinigt.",
                len(discarded_stale),
            )

        # Group injuries by (team_short, position) and by team_short
        by_team_pos: dict[tuple[str, Position], list[tuple[str, InjuryEntry]]] = {}
        unavailable_by_team: dict[str, list[InjuryEntry]] = {}
        for key, entry in injuries_by_key.items():
            unavailable_by_team.setdefault(entry.team_short, []).append(entry)
            if entry.position is not None:
                by_team_pos.setdefault((entry.team_short, entry.position), []).append((key, entry))

        competitors_map: dict[str, list[InjuredCompetitor]] = {}
        for p in players:
            p_key = player_match_key(p.name, p.team_short)
            same_pos = by_team_pos.get((p.team_short, p.position), [])
            comps = [
                InjuredCompetitor(
                    name=entry.name,
                    status=entry.status,
                    expected_return=entry.expected_return,
                )
                for inj_key, entry in same_pos
                if inj_key != p_key
            ]
            competitors_map[p_key] = comps[:3]

        logger.info(
            "Kontext-Collector: %d verletzte/gesperrte Spieler erkannt, Konkurrenz-Kontext zugeordnet.",
            len(injuries_by_key),
        )
        return ContextBundle(
            overrides=overrides,
            self_injured_keys=set(injuries_by_key.keys()),
            injured_competitors_by_player_key=competitors_map,
            unavailable_by_team=unavailable_by_team,
            discarded_stale_injuries=discarded_stale,
        )
