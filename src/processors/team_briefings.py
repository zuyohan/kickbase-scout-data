"""Builds per-club `TeamInfo` briefings (`last_match` + deduplicated `unavailable_players`) for `players_data.json`."""

from __future__ import annotations

import re

from src.collectors.context_collector import ContextBundle, classify_unavailable_type
from src.config import CLUB_BY_SHORT
from src.models import (
    InjuryEntry,
    Position,
    RawPlayerStats,
    ScheduleBundle,
    TeamInfo,
    TeamLastMatch,
    TeamUnavailablePlayer,
)
from src.utils.matching import normalize_ascii_simple, normalize_name

_VERLETZT_WRAPPER_RE = re.compile(r"^verletzt\s*\((.+)\)$", re.IGNORECASE)


def _clean_reason(raw_status: str) -> str:
    cleaned = raw_status.strip()
    if not cleaned:
        return "Verletzt"
    m = _VERLETZT_WRAPPER_RE.match(cleaned)
    if m and m.group(1).strip():
        return m.group(1).strip()
    return cleaned


def _clean_expected_return(raw_return: str | None) -> str | None:
    if not raw_return:
        return None
    cleaned = raw_return.strip()
    if not cleaned or cleaned.lower() in {"unbekannt", "unknown", "tbd", "-"}:
        return None
    return cleaned


def deduplicate_unavailable_players(
    entries: list[InjuryEntry],
    position_by_norm_name: dict[str, Position] | None = None,
) -> list[TeamUnavailablePlayer]:
    """
    Deduplicate unavailable players for a single club by normalized player name,
    resolve `position` from roster lookup if missing, and sort:
    1. `SUSPENDED` alphabetically
    2. `INJURED` alphabetically
    """
    pos_lookup = position_by_norm_name or {}
    merged: dict[str, TeamUnavailablePlayer] = {}

    for entry in entries:
        norm = normalize_name(entry.name)
        simple = normalize_ascii_simple(entry.name)
        if not norm:
            continue

        u_type = entry.unavailable_type or classify_unavailable_type(entry.status)
        reason = _clean_reason(entry.status)
        expected_return = _clean_expected_return(entry.expected_return)
        pos = entry.position or pos_lookup.get(norm) or pos_lookup.get(simple)

        candidate = TeamUnavailablePlayer(
            name=entry.name.strip(),
            position=pos,
            type=u_type,
            reason=reason,
            expected_return=expected_return,
        )

        existing = merged.get(norm)
        if existing is None:
            merged[norm] = candidate
            continue

        # Merge duplicate: SUSPENDED wins over INJURED; prefer specific reason, known position & return date
        winner_type = "SUSPENDED" if (existing.type == "SUSPENDED" or candidate.type == "SUSPENDED") else "INJURED"
        if winner_type == "SUSPENDED":
            winner_reason = (
                candidate.reason
                if candidate.type == "SUSPENDED" and (existing.type != "SUSPENDED" or len(candidate.reason) > len(existing.reason))
                else existing.reason
            )
        else:
            existing_generic = existing.reason.lower() in {"verletzt", "ausfall"}
            cand_generic = candidate.reason.lower() in {"verletzt", "ausfall"}
            if existing_generic and not cand_generic:
                winner_reason = candidate.reason
            elif not existing_generic and cand_generic:
                winner_reason = existing.reason
            else:
                winner_reason = candidate.reason if len(candidate.reason) > len(existing.reason) else existing.reason

        merged[norm] = TeamUnavailablePlayer(
            name=existing.name,
            position=existing.position or candidate.position,
            type=winner_type,
            reason=winner_reason,
            expected_return=existing.expected_return or candidate.expected_return,
        )

    return sorted(
        merged.values(),
        key=lambda item: (0 if item.type == "SUSPENDED" else 1, normalize_ascii_simple(item.name)),
    )


def build_teams_briefings(
    schedule: ScheduleBundle,
    context: ContextBundle,
    raw_players: list[RawPlayerStats],
) -> dict[str, TeamInfo]:
    """
    Build `teams: dict[str, TeamInfo]` for all active Bundesliga clubs
    (key = official canonical team name identical to `players[].team` and `upcoming_bundesliga[].opponent`).
    """
    # Active clubs: primary from Bundesliga standings (18 clubs), supplemented by raw_players if needed
    team_name_by_short: dict[str, str] = {}
    for short, standing in schedule.standings.items():
        team_name_by_short[short] = standing.team
    for p in raw_players:
        if p.team_short not in team_name_by_short:
            team_name_by_short[p.team_short] = p.team
    for short in schedule.last_match_by_team:
        if short not in team_name_by_short:
            club = CLUB_BY_SHORT.get(short)
            if club:
                team_name_by_short[short] = club.canonical_name

    # Position lookup per club for enriching overrides / RSS mentions without explicit position
    pos_lookup_by_team: dict[str, dict[str, Position]] = {}
    for p in raw_players:
        norm_g = normalize_name(p.name)
        norm_s = normalize_ascii_simple(p.name)
        team_map = pos_lookup_by_team.setdefault(p.team_short, {})
        if norm_g:
            team_map[norm_g] = p.position
        if norm_s:
            team_map[norm_s] = p.position

    items: list[tuple[str, TeamInfo]] = []
    for short, canonical_name in team_name_by_short.items():
        fx = schedule.last_match_by_team.get(short)
        last_match: TeamLastMatch | None = None
        if fx is not None:
            last_match = TeamLastMatch(
                date=fx.date,
                competition=fx.competition,
                opponent=fx.opponent,
                is_home=fx.is_home,
                result=fx.result_str,
            )

        raw_unavail = context.unavailable_by_team.get(short, [])
        unavailable = deduplicate_unavailable_players(
            raw_unavail,
            position_by_norm_name=pos_lookup_by_team.get(short),
        )

        items.append(
            (
                canonical_name,
                TeamInfo(
                    team=canonical_name,
                    team_short=short,
                    last_match=last_match,
                    unavailable_players=unavailable,
                ),
            )
        )

    items.sort(key=lambda pair: pair[0])
    return dict(items)
