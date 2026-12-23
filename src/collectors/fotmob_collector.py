"""
Dynamic live FotMob collector for the 1. Bundesliga (league ID 54).

Architecture (100 % live on every run, zero hardcoded stats):
1. Fetch live Bundesliga overview (`https://www.fotmob.com/leagues/54/overview/bundesliga`)
   via `curl_cffi` (Chrome TLS impersonation) to dynamically discover all 18 active clubs
   and the current season's public CDN stat board URLs (`data.fotmob.com/stats/54/season/<id>/*.json`).
2. Fetch all 18 live club squads (`https://www.fotmob.com/teams/<id>/squad/<slug>`) to obtain
   every Bundesliga squad player and FotMob player ID.
3. Fetch key public CDN stat boards (`mins_played.json`, `goals.json`, `expected_goals.json`, etc.)
   to identify all active players (`minutes_played > 0`) and establish fast league-wide totals.
4. Fetch live per-player season details (`https://www.fotmob.com/players/<id>/player`) concurrently
   (max 4 workers, random jitter, exponential backoff on 429/5xx) for every player with > 0 season minutes,
   extracting exact live metrics across all 6 categories (`shooting`, `physical`, `passing`,
   `possession`, `defending`, `discipline`) and leaving genuinely unavailable metrics strictly `None`.
"""

from __future__ import annotations

import json
import logging
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any

import httpx
from curl_cffi import requests as curl_requests

from src.config import (
    DEFAULT_HEADERS,
    FOTMOB_BASE_URL,
    FOTMOB_BUNDESLIGA_LEAGUE_ID,
    FOTMOB_JITTER_RANGE,
    FOTMOB_MAX_WORKERS,
    HTTP_TIMEOUT_SECONDS,
)
from src.models import (
    DefendingDetails,
    DisciplineDetails,
    PassingDetails,
    PerformanceDetails,
    PhysicalDetails,
    PlayerAppearance,
    Position,
    PossessionDetails,
    RawPlayerStats,
    ShootingDetails,
)
from src.utils.matching import player_match_key, resolve_team
from src.utils.translations import translate_absence_reason, translate_expected_return

logger = logging.getLogger(__name__)

_NEXT_DATA_RE = re.compile(
    r'<script[^>]*id="__NEXT_DATA__"[^>]*>(.*?)</script>',
    re.DOTALL,
)

# Public CDN leaderboards containing season totals (used for fast active-player discovery + backup)
_CDN_TOTAL_BOARDS: tuple[str, ...] = (
    "mins_played",
    "goals",
    "goal_assist",
    "expected_goals",
    "expected_goalsontarget",
    "expected_assists",
    "total_att_assist",
    "big_chance_created",
    "clean_sheet",
    "yellow_card",
    "red_card",
    "rating",
    "_save_percentage",
    "_goals_prevented",
)

# Exact FotMob localizedTitleId -> (category, field_name, value_type)
_FOTMOB_STAT_MAP: dict[str, tuple[str, str, str]] = {
    # Shooting
    "goals": ("shooting", "goals", "int"),
    "expected_goals": ("shooting", "xg", "float"),
    "expected_goals_on_target": ("shooting", "xgot", "float"),
    "non_penalty_xg": ("shooting", "non_penalty_xg", "float"),
    "shots": ("shooting", "shots", "int"),
    "shotsontarget": ("shooting", "shots_on_target", "int"),
    "shots_on_target": ("shooting", "shots_on_target", "int"),
    "headed_shots": ("shooting", "headed_shots", "int"),
    # Physical (parsed automatically whenever FotMob provides tracking metrics)
    "physical_metrics_topspeed": ("physical", "top_speed_kmh", "float"),
    "top_speed": ("physical", "top_speed_kmh", "float"),
    "max_speed": ("physical", "top_speed_kmh", "float"),
    "physical_metrics_distance_covered": ("physical", "distance_covered_km", "float"),
    "distance_covered": ("physical", "distance_covered_km", "float"),
    "total_distance": ("physical", "distance_covered_km", "float"),
    "physical_metrics_running": ("physical", "running_km", "float"),
    "running_distance": ("physical", "running_km", "float"),
    "physical_metrics_sprinting": ("physical", "sprinting_km", "float"),
    "sprinting_distance": ("physical", "sprinting_km", "float"),
    "physical_metrics_number_of_sprints": ("physical", "sprints", "int"),
    "number_of_sprints": ("physical", "sprints", "int"),
    "sprints": ("physical", "sprints", "int"),
    # Passing (+ GK distribution)
    "assists": ("passing", "assists", "int"),
    "expected_assists": ("passing", "xa", "float"),
    "successful_passes": ("passing", "successful_passes", "int"),
    "successful_passes_accuracy": ("passing", "successful_passes_pct", "float"),
    "long_balls_accurate": ("passing", "accurate_long_balls", "int"),
    "long_ball_succeeeded_accuracy": ("passing", "accurate_long_balls_pct", "float"),
    "long_ball_succeeded_accuracy": ("passing", "accurate_long_balls_pct", "float"),
    "line_breaking_passes": ("passing", "line_breaking_passes", "int"),
    "chances_created": ("passing", "chances_created", "int"),
    "big_chance_created_team_title": ("passing", "big_chances_created", "int"),
    "big_chances_created": ("passing", "big_chances_created", "int"),
    "crosses_succeeeded": ("passing", "successful_crosses", "int"),
    "crosses_succeeded": ("passing", "successful_crosses", "int"),
    "successful_crosses": ("passing", "successful_crosses", "int"),
    "crosses_succeeeded_accuracy": ("passing", "successful_crosses_pct", "float"),
    "crosses_succeeded_accuracy": ("passing", "successful_crosses_pct", "float"),
    # Possession
    "dribbles_succeeded": ("possession", "successful_dribbles", "int"),
    "successful_dribbles": ("possession", "successful_dribbles", "int"),
    "won_contest_subtitle": ("possession", "successful_dribbles_pct", "float"),
    "dribbles_succeeded_accuracy": ("possession", "successful_dribbles_pct", "float"),
    "duel_won": ("possession", "duels_won", "int"),
    "duels_won": ("possession", "duels_won", "int"),
    "duel_won_percent": ("possession", "duels_won_pct", "float"),
    "duels_won_percent": ("possession", "duels_won_pct", "float"),
    "aerials_won": ("possession", "aerial_duels_won", "int"),
    "aerial_duels_won": ("possession", "aerial_duels_won", "int"),
    "aerials_won_percent": ("possession", "aerial_duels_won_pct", "float"),
    "aerial_duels_won_percent": ("possession", "aerial_duels_won_pct", "float"),
    "touches": ("possession", "touches", "int"),
    "touches_opp_box": ("possession", "touches_in_opp_box", "int"),
    "touches_in_opp_box": ("possession", "touches_in_opp_box", "int"),
    "dispossessed": ("possession", "dispossessed", "int"),
    "fouls_won": ("possession", "fouls_won", "int"),
    # Defending (+ GK goalkeeping overlap)
    "defensive_actions": ("defending", "defensive_contributions", "int"),
    "defensive_contributions": ("defending", "defensive_contributions", "int"),
    "matchstats.headers.tackles": ("defending", "tackles", "int"),
    "tackles": ("defending", "tackles", "int"),
    "interceptions": ("defending", "interceptions", "int"),
    "fouls": ("defending", "fouls_committed", "int"),
    "fouls_committed": ("defending", "fouls_committed", "int"),
    "recoveries": ("defending", "recoveries", "int"),
    "poss_won_att_3rd_team_title": ("defending", "possession_won_final_3rd", "int"),
    "poss_won_att_3rd": ("defending", "possession_won_final_3rd", "int"),
    "dribbled_past": ("defending", "dribbled_past", "int"),
    "clearances": ("defending", "clearances", "int"),
    "clean_sheet_team_title": ("defending", "clean_sheets", "int"),
    "clean_sheets": ("defending", "clean_sheets", "int"),
    "goals_conceded_while_on_pitch": ("defending", "goals_conceded_on_pitch", "int"),
    "goals_conceded": ("defending", "goals_conceded_on_pitch", "int"),
    "expected_goals_against_while_on_pitch": ("defending", "xg_against_on_pitch", "float"),
    # Discipline
    "yellow_cards": ("discipline", "yellow_cards", "int"),
    "red_cards": ("discipline", "red_cards", "int"),
}

# Fallback mapping by English title if localizedTitleId changes in FotMob
_FOTMOB_TITLE_FALLBACK_MAP: dict[str, tuple[str, str, str]] = {
    "goals": ("shooting", "goals", "int"),
    "xg": ("shooting", "xg", "float"),
    "xgot": ("shooting", "xgot", "float"),
    "xg excl. penalty": ("shooting", "non_penalty_xg", "float"),
    "shots": ("shooting", "shots", "int"),
    "shots on target": ("shooting", "shots_on_target", "int"),
    "headed shots": ("shooting", "headed_shots", "int"),
    "top speed": ("physical", "top_speed_kmh", "float"),
    "distance covered": ("physical", "distance_covered_km", "float"),
    "running": ("physical", "running_km", "float"),
    "sprinting": ("physical", "sprinting_km", "float"),
    "number of sprints": ("physical", "sprints", "int"),
    "sprints": ("physical", "sprints", "int"),
    "assists": ("passing", "assists", "int"),
    "xa": ("passing", "xa", "float"),
    "accurate passes": ("passing", "successful_passes", "int"),
    "pass accuracy": ("passing", "successful_passes_pct", "float"),
    "accurate long balls": ("passing", "accurate_long_balls", "int"),
    "long ball accuracy": ("passing", "accurate_long_balls_pct", "float"),
    "line-breaking passes": ("passing", "line_breaking_passes", "int"),
    "chances created": ("passing", "chances_created", "int"),
    "big chances created": ("passing", "big_chances_created", "int"),
    "successful crosses": ("passing", "successful_crosses", "int"),
    "cross accuracy": ("passing", "successful_crosses_pct", "float"),
    "dribbles": ("possession", "successful_dribbles", "int"),
    "dribbles success rate": ("possession", "successful_dribbles_pct", "float"),
    "duels won": ("possession", "duels_won", "int"),
    "duels won %": ("possession", "duels_won_pct", "float"),
    "aerials won": ("possession", "aerial_duels_won", "int"),
    "aerials won %": ("possession", "aerial_duels_won_pct", "float"),
    "touches": ("possession", "touches", "int"),
    "touches in opposition box": ("possession", "touches_in_opp_box", "int"),
    "dispossessed": ("possession", "dispossessed", "int"),
    "fouls won": ("possession", "fouls_won", "int"),
    "defensive actions": ("defending", "defensive_contributions", "int"),
    "defensive contributions": ("defending", "defensive_contributions", "int"),
    "tackles": ("defending", "tackles", "int"),
    "interceptions": ("defending", "interceptions", "int"),
    "fouls committed": ("defending", "fouls_committed", "int"),
    "recoveries": ("defending", "recoveries", "int"),
    "possession won final 3rd": ("defending", "possession_won_final_3rd", "int"),
    "dribbled past": ("defending", "dribbled_past", "int"),
    "clearances": ("defending", "clearances", "int"),
    "clean sheets": ("defending", "clean_sheets", "int"),
    "goals conceded while on pitch": ("defending", "goals_conceded_on_pitch", "int"),
    "goals conceded": ("defending", "goals_conceded_on_pitch", "int"),
    "xg against while on pitch": ("defending", "xg_against_on_pitch", "float"),
    "yellow cards": ("discipline", "yellow_cards", "int"),
    "red cards": ("discipline", "red_cards", "int"),
}


def _parse_int_value(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return max(0, raw)
    if isinstance(raw, float):
        return max(0, int(round(raw)))
    text = str(raw).strip().replace(",", "")
    m = re.search(r"-?\d+(?:\.\d+)?", text)
    if not m:
        return None
    return max(0, int(round(float(m.group(0)))))


def _parse_float_value(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return max(0.0, round(float(raw), 2))
    text = str(raw).strip().replace("%", "").replace(",", ".")
    m = re.search(r"-?\d+(?:\.\d+)?", text)
    if not m:
        return None
    return max(0.0, round(float(m.group(0)), 2))


def _map_squad_group_to_position(group_title: str) -> Position | None:
    low = group_title.strip().lower()
    if "coach" in low or "manager" in low:
        return None
    if "keeper" in low or "goal" in low:
        return "GK"
    if "defend" in low:
        return "DEF"
    if "attack" in low or "forward" in low or "striker" in low:
        return "FW"
    return "MF"


def _map_fotmob_position_codes(codes: list[int] | None) -> Position:
    if not codes:
        return "MF"
    primary = codes[0]
    if primary == 11:
        return "GK"
    if 30 <= primary <= 59:
        return "DEF"
    if primary >= 100 or primary in (83, 87, 88, 104, 105, 106, 107, 115):
        return "FW"
    return "MF"


def _extract_next_data(html: str) -> dict[str, Any] | None:
    m = _NEXT_DATA_RE.search(html)
    if not m:
        return None
    try:
        parsed = json.loads(m.group(1))
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def parse_fotmob_player_page_data(
    player_data: dict[str, Any],
    base_record: RawPlayerStats,
    league_id: int = FOTMOB_BUNDESLIGA_LEAGUE_ID,
) -> bool:
    """
    Parse FotMob SSR `pageProps.data` into `base_record` (in-place).
    Returns True if live Bundesliga season statistics were successfully extracted.
    """
    if not isinstance(player_data, dict):
        return False

    # Optional injury / suspension information directly from FotMob player profile
    inj = player_data.get("injuryInformation")
    if isinstance(inj, dict) and inj.get("name"):
        reason = translate_absence_reason(str(inj.get("name")))
        ret = inj.get("expectedReturn")
        ret_raw: str | None = None
        if isinstance(ret, dict):
            ret_raw = str(ret.get("expectedReturnFallback") or "").strip() or None
        elif isinstance(ret, str) and ret.strip():
            ret_raw = ret.strip()
        localized_ret = translate_expected_return(ret_raw, none_if_unknown=True)
        if any(tok in reason.lower() for tok in ("sperre", "gesperrt", "susp")):
            base_record.suspension_status = reason
        else:
            base_record.injury_status = reason
        if localized_ret:
            base_record.injury_return = localized_ret

    # Check that firstSeasonStats corresponds to the active 1. Bundesliga season
    main_league = player_data.get("mainLeague") or {}
    if isinstance(main_league, dict) and main_league.get("leagueId") not in (None, league_id):
        # Player's mainLeague is not 1. Bundesliga — do not contaminate with other league stats
        return False

    fs = player_data.get("firstSeasonStats")
    if not isinstance(fs, dict):
        return False

    # 1. Top stat card: exact matches, starts, minutes, goals, assists, rating
    top_card = fs.get("topStatCard") or {}
    for item in top_card.get("items") or []:
        if not isinstance(item, dict):
            continue
        loc = str(item.get("localizedTitleId") or "").lower()
        val = item.get("statValue")
        if loc == "minutes_played":
            parsed = _parse_int_value(val)
            if parsed is not None:
                base_record.minutes = parsed
        elif loc == "matches_uppercase":
            parsed = _parse_int_value(val)
            if parsed is not None:
                base_record.games = parsed
        elif loc == "player_started_matches":
            parsed = _parse_int_value(val)
            if parsed is not None:
                base_record.starts = parsed
        elif loc == "rating":
            parsed_f = _parse_float_value(val)
            if parsed_f is not None:
                base_record.fotmob_rating = parsed_f
        elif loc == "goals":
            parsed = _parse_int_value(val)
            if parsed is not None:
                base_record.goals = parsed
        elif loc == "assists":
            parsed = _parse_int_value(val)
            if parsed is not None:
                base_record.assists = parsed

    # 2. Detailed 6-category statsSection
    stats_section = fs.get("statsSection")
    if not isinstance(stats_section, dict):
        return False
    categories = stats_section.get("items") or []
    if not isinstance(categories, list) or not categories:
        return False

    cat_buckets: dict[str, dict[str, Any]] = {
        "shooting": {},
        "physical": {},
        "passing": {},
        "possession": {},
        "defending": {},
        "discipline": {},
    }

    parsed_any = False
    for cat in categories:
        if not isinstance(cat, dict):
            continue
        for stat in cat.get("items") or []:
            if not isinstance(stat, dict):
                continue
            loc = str(stat.get("localizedTitleId") or "").strip().lower()
            title = str(stat.get("title") or "").strip().lower()
            raw_val = stat.get("statValue")

            # Goalkeeper-specific extras stored on RawPlayerStats for GK defending score
            if loc == "saves":
                v_int = _parse_int_value(raw_val)
                if v_int is not None:
                    base_record.saves = v_int
                    parsed_any = True
                continue
            if loc == "save_percentage":
                v_flt = _parse_float_value(raw_val)
                if v_flt is not None:
                    base_record.save_percentage = v_flt
                    parsed_any = True
                continue
            if loc == "goals_prevented":
                # goals_prevented can be negative!
                try:
                    base_record.goals_prevented = round(float(str(raw_val).replace(",", ".")), 2)
                    parsed_any = True
                except (ValueError, TypeError):
                    pass
                continue

            mapping = _FOTMOB_STAT_MAP.get(loc) or _FOTMOB_TITLE_FALLBACK_MAP.get(title)
            if not mapping:
                continue
            bucket_name, field_name, val_type = mapping
            parsed_val = _parse_int_value(raw_val) if val_type == "int" else _parse_float_value(raw_val)
            if parsed_val is not None:
                # FotMob delivers physical distances in meters (e.g. "11167.3 m" or numeric meters)
                if bucket_name == "physical" and field_name in (
                    "distance_covered_km",
                    "running_km",
                    "sprinting_km",
                ):
                    raw_str = str(raw_val or "").strip().lower()
                    is_explicit_meters = raw_str.endswith("m") and not raw_str.endswith("km")
                    if is_explicit_meters or float(parsed_val) > 500.0:
                        parsed_val = round(float(parsed_val) / 1000.0, 2)
                cat_buckets[bucket_name][field_name] = parsed_val
                parsed_any = True

    if not parsed_any:
        return False

    # If FotMob delivered physical distances in meters, also normalize sprinting_km when > distance_covered_km
    phys_b = cat_buckets["physical"]
    dist_km = phys_b.get("distance_covered_km")
    sprint_km = phys_b.get("sprinting_km")
    if (
        isinstance(sprint_km, float)
        and (
            (isinstance(dist_km, float) and sprint_km > dist_km)
            or sprint_km > 40.0
        )
    ):
        phys_b["sprinting_km"] = round(sprint_km / 1000.0, 2)

    # Merge into existing details (preserving any earlier CDN values only where SSR didn't provide them)
    existing = base_record.performance_details
    shooting = ShootingDetails(**{**existing.shooting.model_dump(), **cat_buckets["shooting"]})
    physical = PhysicalDetails(**{**existing.physical.model_dump(), **cat_buckets["physical"]})
    passing = PassingDetails(**{**existing.passing.model_dump(), **cat_buckets["passing"]})
    possession = PossessionDetails(**{**existing.possession.model_dump(), **cat_buckets["possession"]})
    defending = DefendingDetails(**{**existing.defending.model_dump(), **cat_buckets["defending"]})
    discipline = DisciplineDetails(**{**existing.discipline.model_dump(), **cat_buckets["discipline"]})

    base_record.performance_details = PerformanceDetails(
        shooting=shooting,
        physical=physical,
        passing=passing,
        possession=possession,
        defending=defending,
        discipline=discipline,
    )

    # Sync top-level summary fields strictly from live FotMob stats
    if shooting.goals is not None:
        base_record.goals = shooting.goals
    if shooting.xg is not None:
        base_record.xg = shooting.xg
    if shooting.shots is not None:
        base_record.shots = shooting.shots
    if shooting.shots_on_target is not None:
        base_record.shots_on_target = shooting.shots_on_target
    if passing.assists is not None:
        base_record.assists = passing.assists
    if passing.xa is not None:
        base_record.xa = passing.xa
    if passing.chances_created is not None:
        base_record.key_passes = passing.chances_created
    if discipline.yellow_cards is not None:
        base_record.yellow_cards = discipline.yellow_cards
    if discipline.red_cards is not None:
        base_record.red_cards = discipline.red_cards
    if defending.goals_conceded_on_pitch is not None:
        base_record.goals_conceded = defending.goals_conceded_on_pitch
    if possession.fouls_won is not None:
        base_record.fouls_suffered = possession.fouls_won

    # Optional recent match appearances from FotMob profile (backup if ESPN boxscores are missing)
    if not base_record.recent_appearances:
        recent_raw = player_data.get("recentMatches")
        if isinstance(recent_raw, list):
            apps: list[PlayerAppearance] = []
            for rm in recent_raw[:6]:
                if not isinstance(rm, dict):
                    continue
                m_date = str(rm.get("matchDate", {}).get("utcTime") or "")[:10]
                if not re.match(r"^\d{4}-\d{2}-\d{2}$", m_date):
                    continue
                mins = _parse_int_value(rm.get("minutesPlayed")) or 0
                comp = str(rm.get("leagueName") or "Bundesliga")
                opp = str(rm.get("opponentTeamName") or "Gegner")
                started = bool(rm.get("onBench") is False and mins > 0)
                apps.append(
                    PlayerAppearance(
                        date=m_date,
                        competition=comp,
                        opponent=opp,
                        minutes_played=min(120, mins),
                        started=started,
                    )
                )
            if apps:
                base_record.recent_appearances = apps

    base_record.data_source = "fotmob"
    base_record.performance_source = "fotmob"
    return True


def _flatten_lineup_players(raw_collection: Any) -> list[dict[str, Any]]:
    """Flatten FotMob lineup entries (handles both flat lists and nested formation rows)."""
    found: list[dict[str, Any]] = []
    if not isinstance(raw_collection, list):
        return found
    for item in raw_collection:
        if isinstance(item, dict):
            found.append(item)
        elif isinstance(item, list):
            found.extend(_flatten_lineup_players(item))
    return found


def parse_fotmob_match_preview_lineup(
    match_page_props: dict[str, Any],
    players_by_id: dict[int, RawPlayerStats],
    players_by_key: dict[str, RawPlayerStats],
) -> tuple[int, int, int]:
    """
    Extract upcoming-match unavailable players (`injury` & `suspension`) AND
    Predicted XI (`STARTER` / `BENCH`) from a FotMob match preview page (`pageProps`).
    Updates `players_by_id` / `players_by_key` in place.
    Returns `(suspensions_applied, starters_applied, bench_applied)`.
    """
    if not isinstance(match_page_props, dict):
        return 0, 0, 0

    content = match_page_props.get("content") or {}
    if not isinstance(content, dict):
        return 0, 0, 0

    lineup = (
        content.get("lineup")
        or content.get("expectedLineups")
        or content.get("predictedLineup")
        or {}
    )
    if not isinstance(lineup, dict):
        return 0, 0, 0

    susp_count = 0
    starters_count = 0
    bench_count = 0

    def _find_player(entry: dict[str, Any], team_short: str) -> RawPlayerStats | None:
        pid = _parse_int_value(entry.get("id"))
        if pid and pid in players_by_id:
            return players_by_id[pid]
        name = str(entry.get("name") or "").strip()
        if name:
            return players_by_key.get(player_match_key(name, team_short))
        return None

    for side_key in ("homeTeam", "awayTeam"):
        team_obj = lineup.get(side_key)
        if not isinstance(team_obj, dict):
            continue
        team_raw_name = str(team_obj.get("name") or "").strip()
        if not team_raw_name:
            continue
        team_canonical, team_short = resolve_team(team_raw_name)

        # 1. Predicted / confirmed starters
        starters_raw = team_obj.get("starters") or team_obj.get("predictedStarters") or []
        for entry in _flatten_lineup_players(starters_raw):
            rec = _find_player(entry, team_short)
            if rec is not None:
                rec.predicted_xi_status = "STARTER"
                starters_count += 1

        # 2. Predicted / confirmed bench
        subs_raw = team_obj.get("subs") or team_obj.get("bench") or team_obj.get("substitutes") or []
        for entry in _flatten_lineup_players(subs_raw):
            rec = _find_player(entry, team_short)
            if rec is not None and rec.predicted_xi_status != "STARTER":
                rec.predicted_xi_status = "BENCH"
                bench_count += 1

        # 3. Unavailable players (both suspensions & injuries!)
        unavail_raw = team_obj.get("unavailable") or []
        for entry in _flatten_lineup_players(unavail_raw):
            unav_info = entry.get("unavailability") if isinstance(entry.get("unavailability"), dict) else {}
            u_type_raw = str(unav_info.get("type") or "").strip().lower()
            exp_return = translate_expected_return(
                str(unav_info.get("expectedReturn") or "").strip() or None,
                none_if_unknown=True,
            )

            rec = _find_player(entry, team_short)
            if rec is None:
                # Create a lightweight squad stub if a youth/reserve suspended or injured player wasn't in squad list
                pid = _parse_int_value(entry.get("id"))
                p_name = str(entry.get("name") or "").strip()
                if not p_name:
                    continue
                rec = RawPlayerStats(
                    name=p_name,
                    team=team_canonical,
                    team_short=team_short,
                    position="MF",
                    fotmob_id=pid,
                    data_source="fotmob",
                    performance_source="fotmob",
                    performance_details=PerformanceDetails(),
                )
                if pid:
                    players_by_id[pid] = rec
                players_by_key[player_match_key(p_name, team_short)] = rec

            if "susp" in u_type_raw or "card" in u_type_raw:
                susp_count += 1
                if not rec.suspension_status:
                    raw_reason = str(unav_info.get("reason") or unav_info.get("type") or "Suspended")
                    localized = translate_absence_reason(raw_reason)
                    if localized == "Gesperrt" and rec.yellow_cards in (5, 10, 15):
                        localized = "Gelbsperre"
                    rec.suspension_status = localized
                if not rec.injury_return:
                    rec.injury_return = exp_return or "Nächstes Spiel"
            else:
                if not rec.injury_status:
                    raw_reason = str(unav_info.get("reason") or unav_info.get("type") or "Injured")
                    rec.injury_status = translate_absence_reason(raw_reason)
                if exp_return and not rec.injury_return:
                    rec.injury_return = exp_return

    return susp_count, starters_count, bench_count


class FotMobCollector:
    """Live dynamic Bundesliga collector powered by FotMob public SSR pages + open CDN JSONs."""

    def __init__(
        self,
        max_workers: int = FOTMOB_MAX_WORKERS,
        timeout: float = HTTP_TIMEOUT_SECONDS,
    ) -> None:
        self.max_workers = max(1, min(5, max_workers))
        self.timeout = timeout
        self._thread_local = threading.local()

    def _get_session(self) -> curl_requests.Session:
        sess = getattr(self._thread_local, "session", None)
        if sess is None:
            sess = curl_requests.Session(impersonate="chrome")
            self._thread_local.session = sess
        return sess

    def _get_text(self, url: str, retries: int = 3) -> str | None:
        """Fetch URL via curl_cffi (Chrome TLS impersonation) with jitter & exponential backoff."""
        for attempt in range(retries):
            if attempt > 0:
                backoff = (0.7 * (2 ** (attempt - 1))) + random.uniform(0.1, 0.35)
                time.sleep(backoff)
            else:
                time.sleep(random.uniform(*FOTMOB_JITTER_RANGE))

            try:
                resp = self._get_session().get(
                    url,
                    timeout=self.timeout,
                    headers={
                        "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
                        "Accept-Language": "en-US,en;q=0.9,de;q=0.8",
                    },
                )
                if resp.status_code == 200:
                    return resp.text
                if resp.status_code in (429, 500, 502, 503, 504):
                    logger.debug("FotMob HTTP %s bei %s (Versuch %d/%d)", resp.status_code, url, attempt + 1, retries)
                    continue
                logger.debug("FotMob HTTP %s bei %s — kein Retry.", resp.status_code, url)
                return None
            except Exception as exc:
                logger.debug("FotMob Request-Fehler (%s, Versuch %d): %s", url, attempt + 1, exc)
                # Fallback auf Standard-httpx bei unerwartetem curl_cffi-Fehler im letzten Versuch
                if attempt == retries - 1:
                    try:
                        r_fb = httpx.get(url, timeout=self.timeout, follow_redirects=True, headers=DEFAULT_HEADERS)
                        if r_fb.status_code == 200:
                            return r_fb.text
                    except Exception:
                        pass
        return None

    def collect(
        self,
        now_utc: datetime | None = None,
    ) -> tuple[list[RawPlayerStats], list[str]]:
        _ = now_utc or datetime.now(timezone.utc)
        warnings: list[str] = []

        # 1. Dynamic league overview: 18 Bundesliga teams + live season CDN stat URLs
        overview_url = f"{FOTMOB_BASE_URL}/leagues/{FOTMOB_BUNDESLIGA_LEAGUE_ID}/overview/bundesliga"
        overview_html = self._get_text(overview_url)
        if not overview_html:
            warnings.append("FotMob Bundesliga-Übersicht nicht erreichbar — kompletter Fallback aktiv.")
            return [], warnings

        overview_nd = _extract_next_data(overview_html)
        if not overview_nd:
            warnings.append("FotMob Bundesliga-Übersicht enthielt kein __NEXT_DATA__ — Fallback aktiv.")
            return [], warnings

        page_props = overview_nd.get("props", {}).get("pageProps") or {}
        teams = self._extract_league_teams(page_props)
        cdn_boards = self._extract_cdn_board_urls(page_props)

        if not teams:
            warnings.append("FotMob lieferte keine Bundesliga-Vereine — Fallback aktiv.")
            return [], warnings

        logger.info(
            "FotMob Bundesliga-Übersicht geladen: %d Vereine, %d öffentliche Statistik-Boards.",
            len(teams),
            len(cdn_boards),
        )

        # 2. Fetch all 18 Bundesliga club squads dynamically
        players_by_id: dict[int, RawPlayerStats] = {}
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            squad_futures = {
                pool.submit(self._fetch_team_squad, t_id, t_name, t_url): (t_id, t_name)
                for t_id, t_name, t_url in teams
            }
            for fut in as_completed(squad_futures):
                t_id, t_name = squad_futures[fut]
                try:
                    squad_players = fut.result()
                    for p in squad_players:
                        if p.fotmob_id is not None:
                            players_by_id[p.fotmob_id] = p
                except Exception as exc:
                    warnings.append(f"FotMob Kader {t_name} ({t_id}) fehlgeschlagen: {exc}")

        logger.info("FotMob Kader-Abruf abgeschlossen: %d Bundesligaspieler gefunden.", len(players_by_id))

        # 2b. Fetch upcoming Bundesliga matchday previews (9 matches = all 18 clubs) for suspensions + Predicted XI
        players_by_key: dict[str, RawPlayerStats] = {
            player_match_key(rec.name, rec.team_short): rec for rec in players_by_id.values()
        }
        preview_urls = self._extract_next_round_match_urls(page_props)
        if preview_urls:
            total_susp = 0
            total_starters = 0
            total_bench = 0
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                preview_futures = {
                    pool.submit(self._fetch_match_preview, m_url): m_url for m_url in preview_urls
                }
                for fut in as_completed(preview_futures):
                    m_url = preview_futures[fut]
                    try:
                        m_props = fut.result()
                        if m_props:
                            sc, stc, bc = parse_fotmob_match_preview_lineup(
                                m_props, players_by_id, players_by_key
                            )
                            total_susp += sc
                            total_starters += stc
                            total_bench += bc
                    except Exception as exc:
                        logger.debug("FotMob Spielvorschau %s fehlgeschlagen: %s", m_url, exc)
            logger.info(
                "FotMob Spieltags-Vorschauen (%d Spiele): %d Sperren, %d Predicted-XI Starter, %d Bank.",
                len(preview_urls),
                total_susp,
                total_starters,
                total_bench,
            )

        # 3. Fetch fast league-wide CDN stat boards (identifies all players with >0 mins + backup totals)
        active_ids: set[int] = set()
        selected_boards = {
            name: url for name, url in cdn_boards.items() if name in _CDN_TOTAL_BOARDS
        }
        if selected_boards:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                board_futures = {
                    pool.submit(self._fetch_cdn_board, b_name, b_url): b_name
                    for b_name, b_url in selected_boards.items()
                }
                for fut in as_completed(board_futures):
                    b_name = board_futures[fut]
                    try:
                        entries = fut.result()
                        self._apply_cdn_board(b_name, entries, players_by_id, active_ids)
                    except Exception as exc:
                        logger.debug("FotMob CDN Board %s fehlgeschlagen: %s", b_name, exc)

        # Ensure every player with >0 minutes OR flagged injured/suspended on squad page gets detail fetch
        target_ids = sorted(
            pid
            for pid, rec in players_by_id.items()
            if rec.minutes > 0 or pid in active_ids or rec.injury_status is not None or rec.suspension_status is not None
        )
        logger.info(
            "Lade FotMob Live-Detailstatistiken für %d aktive Bundesliga-Spieler (max %d parallele Requests)…",
            len(target_ids),
            self.max_workers,
        )

        # 4. Concurrent per-player live detail fetch (only for players with > 0 season minutes!)
        detailed_ok = 0
        detailed_fail = 0
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            detail_futures = {
                pool.submit(self._fetch_player_detail, pid): pid for pid in target_ids
            }
            for fut in as_completed(detail_futures):
                pid = detail_futures[fut]
                rec = players_by_id.get(pid)
                if rec is None:
                    continue
                try:
                    pdata = fut.result()
                    if pdata and parse_fotmob_player_page_data(pdata, rec):
                        detailed_ok += 1
                    elif rec.minutes > 0:
                        detailed_fail += 1
                except Exception as exc:
                    if rec.minutes > 0:
                        detailed_fail += 1
                    logger.debug("FotMob Detail-Fehler für Spieler %d: %s", pid, exc)

        if detailed_fail > 0:
            warnings.append(
                f"FotMob Detailabruf: {detailed_ok}/{len(target_ids)} aktive Spieler voll geladen "
                f"({detailed_fail} via CDN/Fallback)."
            )

        logger.info(
            "FotMob Live-Collector fertig: %d Kader-Spieler gesamt, %d mit vollständigen FotMob-Detailstatistiken.",
            len(players_by_id),
            detailed_ok,
        )

        # Deduplicate cleanly by (normalized_name, team_short)
        deduped: dict[str, RawPlayerStats] = {}
        for rec in players_by_id.values():
            k = player_match_key(rec.name, rec.team_short)
            existing = deduped.get(k)
            if existing is None or rec.minutes > existing.minutes:
                deduped[k] = rec

        return list(deduped.values()), warnings

    def _extract_league_teams(self, page_props: dict[str, Any]) -> list[tuple[int, str, str]]:
        teams: list[tuple[int, str, str]] = []
        table = page_props.get("table") or []
        if isinstance(table, list) and table:
            rows = (
                table[0].get("data", {}).get("table", {}).get("all")
                if isinstance(table[0], dict)
                else []
            )
            for row in rows or []:
                if not isinstance(row, dict):
                    continue
                tid = _parse_int_value(row.get("id"))
                name = str(row.get("name") or "").strip()
                page_url = str(row.get("pageUrl") or "").strip()
                if tid and name and page_url:
                    teams.append((tid, name, page_url))
        return teams

    def _extract_cdn_board_urls(self, page_props: dict[str, Any]) -> dict[str, str]:
        boards: dict[str, str] = {}
        stats = page_props.get("stats") or {}
        if isinstance(stats, dict):
            for entry in stats.get("players") or []:
                if not isinstance(entry, dict):
                    continue
                name = str(entry.get("name") or "").strip()
                url = str(entry.get("fetchAllUrl") or "").strip()
                if name and url.startswith("https://"):
                    boards[name] = url
        return boards

    def _extract_next_round_match_urls(self, page_props: dict[str, Any]) -> list[str]:
        """Extract page URLs for all 9 upcoming Bundesliga matches of the next unplayed matchday."""
        fixtures = page_props.get("fixtures") or {}
        all_matches = fixtures.get("allMatches") if isinstance(fixtures, dict) else []
        if not isinstance(all_matches, list):
            return []

        unplayed = [
            m
            for m in all_matches
            if isinstance(m, dict)
            and not (m.get("status") or {}).get("finished")
            and not (m.get("status") or {}).get("cancelled")
            and m.get("pageUrl")
        ]
        if not unplayed:
            return []

        next_round = unplayed[0].get("round")
        round_matches = [m for m in unplayed if m.get("round") == next_round] if next_round is not None else unplayed[:9]
        return [f"{FOTMOB_BASE_URL}{str(m['pageUrl']).strip()}" for m in round_matches[:9]]

    def _fetch_match_preview(self, url: str) -> dict[str, Any] | None:
        html = self._get_text(url)
        if not html:
            return None
        nd = _extract_next_data(html)
        if not nd:
            return None
        pp = nd.get("props", {}).get("pageProps")
        return pp if isinstance(pp, dict) else None

    def _fetch_team_squad(
        self, team_id: int, team_raw_name: str, overview_page_url: str
    ) -> list[RawPlayerStats]:
        squad_path = overview_page_url.replace("/overview/", "/squad/")
        url = f"{FOTMOB_BASE_URL}{squad_path}"
        html = self._get_text(url)
        if not html:
            return []
        nd = _extract_next_data(html)
        if not nd:
            return []

        fallback = nd.get("props", {}).get("pageProps", {}).get("fallback") or {}
        team_blob = fallback.get(f"team-{team_id}")
        if not isinstance(team_blob, dict):
            team_blob = next(
                (v for v in fallback.values() if isinstance(v, dict) and "squad" in v),
                None,
            )
        if not isinstance(team_blob, dict):
            return []

        squad_container = team_blob.get("squad") or {}
        groups = squad_container.get("squad") if isinstance(squad_container, dict) else squad_container
        if not isinstance(groups, list):
            return []

        team_name, team_short = resolve_team(team_raw_name)
        records: list[RawPlayerStats] = []
        for group in groups:
            if not isinstance(group, dict):
                continue
            pos = _map_squad_group_to_position(str(group.get("title") or ""))
            if pos is None:
                continue  # Coach überspringen
            for member in group.get("members") or []:
                if not isinstance(member, dict):
                    continue
                pid = _parse_int_value(member.get("id"))
                name = str(member.get("name") or "").strip()
                if not pid or not name:
                    continue

                squad_inj_status: str | None = None
                squad_inj_return: str | None = None
                squad_susp_status: str | None = None
                if member.get("suspended"):
                    squad_susp_status = "Gesperrt"
                if member.get("injured") or isinstance(member.get("injury"), dict):
                    inj_obj = member.get("injury") if isinstance(member.get("injury"), dict) else {}
                    squad_inj_status = "Verletzt"
                    exp_raw = str(inj_obj.get("expectedReturn") or "").strip() or None
                    squad_inj_return = translate_expected_return(exp_raw, none_if_unknown=True)

                records.append(
                    RawPlayerStats(
                        name=name,
                        team=team_name,
                        team_short=team_short,
                        position=pos,
                        fotmob_id=pid,
                        injury_status=squad_inj_status,
                        injury_return=squad_inj_return,
                        suspension_status=squad_susp_status,
                        data_source="fotmob",
                        performance_source="fotmob",
                        performance_details=PerformanceDetails(),
                    )
                )
        return records

    def _fetch_cdn_board(self, board_name: str, url: str) -> list[dict[str, Any]]:
        text = self._get_text(url)
        if not text:
            return []
        try:
            payload = json.loads(text)
            top_lists = payload.get("TopLists") or []
            if top_lists and isinstance(top_lists[0], dict):
                stat_list = top_lists[0].get("StatList") or []
                return [item for item in stat_list if isinstance(item, dict)]
        except Exception as exc:
            logger.debug("FotMob CDN Board %s JSON-Fehler: %s", board_name, exc)
        return []

    def _apply_cdn_board(
        self,
        board_name: str,
        entries: list[dict[str, Any]],
        players_by_id: dict[int, RawPlayerStats],
        active_ids: set[int],
    ) -> None:
        for item in entries:
            pid = _parse_int_value(item.get("ParticiantId") or item.get("ParticipantId"))
            if not pid:
                continue
            mins = _parse_int_value(item.get("MinutesPlayed")) or 0
            matches = _parse_int_value(item.get("MatchesPlayed")) or 0
            if mins > 0:
                active_ids.add(pid)

            rec = players_by_id.get(pid)
            if rec is None:
                # Include players who played minutes this season even if recently transferred/not in squad view
                p_name = str(item.get("ParticipantName") or "").strip()
                t_raw = str(item.get("TeamName") or "").strip()
                if not p_name or not t_raw:
                    continue
                t_name, t_short = resolve_team(t_raw)
                rec = RawPlayerStats(
                    name=p_name,
                    team=t_name,
                    team_short=t_short,
                    position=_map_fotmob_position_codes(item.get("Positions")),
                    fotmob_id=pid,
                    data_source="fotmob",
                    performance_source="fotmob",
                    performance_details=PerformanceDetails(),
                )
                players_by_id[pid] = rec

            if mins > rec.minutes:
                rec.minutes = mins
            if matches > rec.games:
                rec.games = matches

            val = item.get("StatValue")
            det = rec.performance_details
            if board_name == "goals":
                v = _parse_int_value(val)
                if v is not None:
                    rec.goals = v
                    det.shooting.goals = v
            elif board_name == "expected_goals":
                v_f = _parse_float_value(val)
                if v_f is not None:
                    rec.xg = v_f
                    det.shooting.xg = v_f
            elif board_name == "expected_goalsontarget":
                v_f = _parse_float_value(val)
                if v_f is not None:
                    det.shooting.xgot = v_f
            elif board_name == "goal_assist":
                v = _parse_int_value(val)
                if v is not None:
                    rec.assists = v
                    det.passing.assists = v
            elif board_name == "expected_assists":
                v_f = _parse_float_value(val)
                if v_f is not None:
                    rec.xa = v_f
                    det.passing.xa = v_f
            elif board_name == "total_att_assist":
                v = _parse_int_value(val)
                if v is not None:
                    rec.key_passes = v
                    det.passing.chances_created = v
            elif board_name == "big_chance_created":
                v = _parse_int_value(val)
                if v is not None:
                    det.passing.big_chances_created = v
            elif board_name == "clean_sheet":
                v = _parse_int_value(val)
                if v is not None:
                    det.defending.clean_sheets = v
            elif board_name == "yellow_card":
                v = _parse_int_value(val)
                if v is not None:
                    rec.yellow_cards = v
                    det.discipline.yellow_cards = v
            elif board_name == "red_card":
                v = _parse_int_value(val)
                if v is not None:
                    rec.red_cards = v
                    det.discipline.red_cards = v
            elif board_name == "rating":
                v_f = _parse_float_value(val)
                if v_f is not None:
                    rec.fotmob_rating = v_f
            elif board_name == "_save_percentage":
                v_f = _parse_float_value(val)
                if v_f is not None:
                    rec.save_percentage = v_f
            elif board_name == "_goals_prevented":
                try:
                    rec.goals_prevented = round(float(val), 2)
                except (TypeError, ValueError):
                    pass

    def _fetch_player_detail(self, fotmob_id: int) -> dict[str, Any] | None:
        url = f"{FOTMOB_BASE_URL}/players/{fotmob_id}/player"
        html = self._get_text(url, retries=3)
        if not html:
            return None
        nd = _extract_next_data(html)
        if not nd:
            return None
        pdata = nd.get("props", {}).get("pageProps", {}).get("data")
        return pdata if isinstance(pdata, dict) else None
