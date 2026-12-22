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
from src.models import InjuredCompetitor, InjuryEntry, NewsArticle, Position, RawPlayerStats
from src.utils.matching import (
    extract_surname,
    normalize_ascii_simple,
    normalize_name,
    player_match_key,
    resolve_team,
)

logger = logging.getLogger(__name__)

_INJURY_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bkreuzband(?:riss)?\b", re.IGNORECASE), "Verletzt (Kreuzband)"),
    (re.compile(r"\bsyndesmose\w*\b", re.IGNORECASE), "Verletzt (Syndesmose)"),
    (re.compile(r"\bmuskelfaserriss\b", re.IGNORECASE), "Verletzt (Muskelfaserriss)"),
    (re.compile(r"\bmuskelverletzung|muskulär\w*\b", re.IGNORECASE), "Verletzt (Muskelverletzung)"),
    (re.compile(r"\badduktoren\w*\b", re.IGNORECASE), "Verletzt (Adduktoren)"),
    (re.compile(r"\boberschenkel\w*\b", re.IGNORECASE), "Verletzt (Oberschenkel)"),
    (re.compile(r"\bknie(?:verletzung|probleme)?\b", re.IGNORECASE), "Verletzt (Knie)"),
    (re.compile(r"\bwade(?:nverletzung|nprobleme)?\b", re.IGNORECASE), "Verletzt (Wade)"),
    (re.compile(r"\bsprunggelenk\w*\b", re.IGNORECASE), "Verletzt (Sprunggelenk)"),
    (re.compile(r"\b(?:rot|gelb-?rot|gelb)?sperre|gesperrt\b", re.IGNORECASE), "Gesperrt"),
    (re.compile(r"\berkältet|erkältung|infekt|krank\b", re.IGNORECASE), "Krank / Infekt"),
    (re.compile(r"\bfällt\s+(?:aus|lange\s+aus)|verletzt|ausfall|operation\b", re.IGNORECASE), "Verletzt"),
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
            manual_injuries.append(
                InjuryEntry(
                    name=name,
                    team_short=team_short,
                    position=pos,
                    status=str(entry.get("status") or "Verletzt"),
                    expected_return=str(entry.get("expected_return") or "Unbekannt"),
                    source="manual",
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


def _detect_injury_status(text: str) -> str | None:
    for pattern, label in _INJURY_PATTERNS:
        if pattern.search(text):
            return label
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
    ) -> ContextBundle:
        overrides = load_manual_overrides(self.overrides_path)
        injuries_by_key: dict[str, InjuryEntry] = {}

        # 1. Structured injuries from stats collector (e.g. ESPN roster injuries)
        for p in players:
            if p.injury_status:
                key = player_match_key(p.name, p.team_short)
                injuries_by_key[key] = InjuryEntry(
                    name=p.name,
                    team_short=p.team_short,
                    position=p.position,
                    status=p.injury_status,
                    expected_return=p.injury_return or "Unbekannt",
                    source="stats",
                )

        # 2. RSS / Press Conference injury extraction
        for art in articles:
            combined_text = f"{art.title}. {art.summary}"
            status = _detect_injury_status(combined_text)
            if not status:
                continue
            # Ignore positive comeback headlines ("zurück im Mannschaftstraining", "wieder fit")
            if re.search(r"\b(?:wieder fit|comeback|zurück im training|entwarnung)\b", combined_text, re.IGNORECASE):
                continue

            text_norm = normalize_name(combined_text)
            text_simple = normalize_ascii_simple(combined_text)
            expected_return = _detect_expected_return(combined_text)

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
                        art.team_short_hint == p.team_short
                        or _article_mentions_club(text_norm, p.team_short)
                    )
                ):
                    matched = True

                if matched:
                    key = player_match_key(p.name, p.team_short)
                    if key not in injuries_by_key:
                        injuries_by_key[key] = InjuryEntry(
                            name=p.name,
                            team_short=p.team_short,
                            position=p.position,
                            status=status,
                            expected_return=expected_return,
                            source=art.source,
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
                status=manual.status,
                expected_return=manual.expected_return,
                source="manual",
            )

        # Group injuries by (team_short, position)
        by_team_pos: dict[tuple[str, Position], list[tuple[str, InjuryEntry]]] = {}
        for key, entry in injuries_by_key.items():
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
        )
