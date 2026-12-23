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
from pathlib import Path
from typing import Any

from src.config import CLUB_BY_SHORT, MANUAL_OVERRIDES_PATH
from src.models import (
    InjuredCompetitor,
    InjuryEntry,
    NewsArticle,
    Position,
    RawPlayerStats,
    UnavailableType,
)
from src.utils.matching import (
    extract_surname,
    normalize_ascii_simple,
    normalize_name,
    player_match_key,
    resolve_team,
)
from src.utils.translations import translate_absence_reason, translate_expected_return

logger = logging.getLogger(__name__)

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
            pos: Position | None = pos_raw if pos_raw in ("GK", "DEF", "MF", "FW") else None  # type: ignore[assignment]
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


class ContextCollector:
    """Builds injury/suspension context and maps injured competitors per player."""

    def __init__(self, overrides_path: Path = MANUAL_OVERRIDES_PATH) -> None:
        self.overrides_path = overrides_path

    def collect(
        self,
        players: list[RawPlayerStats],
        articles: list[NewsArticle],
        extra_absences: list[InjuryEntry] | None = None,
    ) -> ContextBundle:
        overrides = load_manual_overrides(self.overrides_path)
        injuries_by_key: dict[str, InjuryEntry] = {}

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
                )

        # 2. RSS / Press Conference injury & suspension extraction
        for art in articles:
            combined_text = f"{art.title}. {art.summary}"
            detected = _detect_injury_status(combined_text)
            if not detected:
                continue
            status, u_type = detected
            # Ignore positive comeback headlines ("zurück im Mannschaftstraining", "wieder fit")
            if u_type == "INJURED" and re.search(
                r"\b(?:wieder fit|comeback|zurück im training|entwarnung)\b",
                combined_text,
                re.IGNORECASE,
            ):
                continue

            text_norm = normalize_name(combined_text)
            text_simple = normalize_ascii_simple(combined_text)
            expected_return = _detect_expected_return(combined_text)
            art_teams = set(art.team_short_hints)
            if art.team_short_hint:
                art_teams.add(art.team_short_hint)

            for p in players:
                full_norm = normalize_name(p.name)
                full_simple = normalize_ascii_simple(p.name)
                surname = extract_surname(p.name)

                matched = False
                if len(full_norm) >= 5 and (full_norm in text_norm or full_simple in text_simple):
                    matched = True
                elif (
                    len(surname) >= 5
                    and surname not in _AMBIGUOUS_SURNAMES
                    and re.search(rf"\b{re.escape(surname)}\b", text_norm)
                    and (
                        p.team_short in art_teams
                        or _article_mentions_club(text_norm, p.team_short)
                    )
                ):
                    matched = True

                if matched:
                    key = player_match_key(p.name, p.team_short)
                    existing_entry = injuries_by_key.get(key)
                    # Let explicit RSS suspensions upgrade a generic entry, or add new entries
                    if existing_entry is None or (
                        u_type == "SUSPENDED" and existing_entry.unavailable_type != "SUSPENDED"
                    ):
                        injuries_by_key[key] = InjuryEntry(
                            name=p.name,
                            team_short=p.team_short,
                            position=p.position,
                            status=translate_absence_reason(status),
                            expected_return=translate_expected_return(expected_return) or "Unbekannt",
                            source=art.source,
                            unavailable_type=u_type,
                        )

        # 2b. Freshly detected absences from AI PressAnalyzer (Gemini)
        if extra_absences:
            for extra in extra_absences:
                key = player_match_key(extra.name, extra.team_short)
                pos = extra.position
                if pos is None:
                    for p in players:
                        if player_match_key(p.name, p.team_short) == key:
                            pos = p.position
                            break
                translated_status = translate_absence_reason(extra.status)
                translated_ret = translate_expected_return(extra.expected_return) or "Unbekannt"
                existing_entry = injuries_by_key.get(key)
                if existing_entry is None:
                    injuries_by_key[key] = InjuryEntry(
                        name=extra.name,
                        team_short=extra.team_short,
                        position=pos,
                        status=translated_status,
                        expected_return=translated_ret,
                        source=extra.source,
                        unavailable_type=extra.unavailable_type,
                    )
                else:
                    # Upgrade generic "Verletzt" or promote to SUSPENDED if newly confirmed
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
                    injuries_by_key[key] = InjuryEntry(
                        name=existing_entry.name,
                        team_short=existing_entry.team_short,
                        position=existing_entry.position or pos,
                        status=winner_status,
                        expected_return=winner_ret,
                        source=existing_entry.source,
                        unavailable_type=winner_type,
                    )

        # 3. Manual overrides (highest priority)
        for manual in overrides.injured_players:
            key = player_match_key(manual.name, manual.team_short)
            # Infer position from roster if omitted in override
            pos = manual.position
            if pos is None:
                for p in players:
                    if player_match_key(p.name, p.team_short) == key:
                        pos = p.position
                        break
            injuries_by_key[key] = InjuryEntry(
                name=manual.name,
                team_short=manual.team_short,
                position=pos,
                status=translate_absence_reason(manual.status),
                expected_return=translate_expected_return(manual.expected_return) or "Unbekannt",
                source="manual",
                unavailable_type=manual.unavailable_type,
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
        )
