"""
Multi-stage Kickbase Matchday Points Prediction Engine (`src/processors/points_predictor.py`).

Predicts expected Kickbase points for each Bundesliga player's upcoming Bundesliga matchday
using live FotMob / fallback season statistics, availability, injury/suspension prognosis,
workload, and opponent context (`teams`):

1. Expected playing minutes (`0..90`) from health, startelf probability, typical starter minutes,
   workload fatigue, and substitute appearance rate.
2. Five calibrated Kickbase scoring components:
   - `raw_points`: Opta-aligned per-90 match actions with Empirical Bayes shrinkage below 270 min
     and position-specific matchup tilt (offensive volume vs. defensive actions).
   - `scorer_points`: Damped `xG/90` & `xA/90` (+10 % set-piece boost) × opponent difficulty,
     home/away, opponent defensive absences, and opponent Englische Woche × Kickbase goal/assist values.
   - `team_clean_sheet_bonus`: Expected startelf/sub bonus, win/draw/loss points, position-specific
     clean sheet bonus, and goals-conceded malus derived from matchup probabilities.
   - `risk_adjustment`: Expected yellow/red card deductions, high-workload fatigue, and doubtful fitness.
   - `expected_points`, `range_low` (Floor), `range_high` (Ceiling), `confidence` (`HIGH`/`MEDIUM`/`LOW`),
     and 3–5 concise German driver bullets (`factors`).
"""

from __future__ import annotations

from datetime import date

from src.models import (
    MatchdayPrediction,
    Performance,
    PlayerHealth,
    Position,
    PredictionBreakdown,
    PredictionConfidence,
    RawPlayerStats,
    TeamInfo,
    UpcomingBundesligaMatch,
    Workload,
)
from src.utils.matching import normalize_ascii_simple, normalize_name

# ---------------------------------------------------------------------------
# Calibrated Kickbase scoring & positional baseline constants
# ---------------------------------------------------------------------------

# Kickbase goal values by position (Assist is always 35)
GOAL_POINTS_BY_POSITION: dict[Position, float] = {
    "GK": 100.0,
    "DEF": 100.0,
    "MID": 90.0,
    "FWD": 80.0,
}
ASSIST_POINTS = 35.0

# Position-specific Clean Sheet bonus & goals-conceded malus (per goal conceded on pitch)
CLEAN_SHEET_BONUS_BY_POS: dict[Position, float] = {
    "GK": 30.0,
    "DEF": 20.0,
    "MID": 10.0,
    "FWD": 0.0,
}
GOALS_CONCEDED_MALUS_BY_POS: dict[Position, float] = {
    "GK": 10.0,
    "DEF": 7.0,
    "MID": 3.0,
    "FWD": 1.0,
}

# Offensive matchup multipliers by opponent difficulty (1 = easiest .. 5 = hardest)
DIFFICULTY_OFFENSIVE_MULT: dict[int, float] = {
    1: 1.30,
    2: 1.15,
    3: 1.00,
    4: 0.85,
    5: 0.72,
}

# Match outcome & defensive probabilities: (difficulty, is_home) -> (p_win, p_draw, p_loss, p_cs, xga)
MATCH_OUTCOME_TABLE: dict[tuple[int, bool], tuple[float, float, float, float, float]] = {
    (1, True): (0.72, 0.18, 0.10, 0.46, 0.75),
    (1, False): (0.58, 0.23, 0.19, 0.35, 1.00),
    (2, True): (0.58, 0.24, 0.18, 0.38, 1.00),
    (2, False): (0.45, 0.26, 0.29, 0.28, 1.25),
    (3, True): (0.44, 0.28, 0.28, 0.30, 1.25),
    (3, False): (0.32, 0.28, 0.40, 0.22, 1.50),
    (4, True): (0.30, 0.27, 0.43, 0.22, 1.55),
    (4, False): (0.20, 0.24, 0.56, 0.15, 1.85),
    (5, True): (0.18, 0.24, 0.58, 0.14, 1.95),
    (5, False): (0.11, 0.19, 0.70, 0.09, 2.30),
}
NEUTRAL_MATCH_OUTCOME = (0.38, 0.28, 0.34, 0.26, 1.38)

# Positional league averages per 90 min (used for Empirical Bayes damping below 270 min
# and honest non-zero baselines when an individual FotMob field is None)
POS_PRIOR_XG_P90: dict[Position, float] = {"GK": 0.0, "DEF": 0.05, "MID": 0.14, "FWD": 0.34}
POS_PRIOR_XA_P90: dict[Position, float] = {"GK": 0.0, "DEF": 0.06, "MID": 0.15, "FWD": 0.12}
POS_PRIOR_YELLOW_P90: dict[Position, float] = {"GK": 0.05, "DEF": 0.19, "MID": 0.18, "FWD": 0.13}
POS_PRIOR_RED_P90: dict[Position, float] = {"GK": 0.005, "DEF": 0.012, "MID": 0.008, "FWD": 0.006}
POS_DEFAULT_START_MINS: dict[Position, float] = {"GK": 89.0, "DEF": 82.0, "MID": 78.0, "FWD": 75.0}

# Positional per-90 baseline counts for raw-point metrics (used ONLY when an individual field is None)
_METRIC_BASELINE_P90: dict[Position, dict[str, float]] = {
    "GK": {
        "successful_passes": 25.0,
        "accurate_long_balls": 5.0,
        "line_breaking_passes": 1.2,
        "chances_created": 0.05,
        "big_chances_created": 0.0,
        "shots_on_target": 0.0,
        "successful_dribbles": 0.05,
        "duels_won": 0.5,
        "aerial_duels_won": 0.3,
        "tackles": 0.1,
        "interceptions": 0.1,
        "recoveries": 6.5,
        "clearances": 0.6,
        "fouls_won": 0.2,
        "dispossessed": 0.05,
        "fouls_committed": 0.05,
        "dribbled_past": 0.05,
        "saves": 3.0,
        "high_claims": 0.6,
        "acted_as_sweeper": 0.6,
        "errors_led_to_goal": 0.05,
    },
    "DEF": {
        "successful_passes": 48.0,
        "accurate_long_balls": 3.2,
        "line_breaking_passes": 4.8,
        "chances_created": 0.55,
        "big_chances_created": 0.08,
        "shots_on_target": 0.18,
        "successful_dribbles": 0.45,
        "duels_won": 4.8,
        "aerial_duels_won": 2.2,
        "tackles": 1.5,
        "interceptions": 1.2,
        "recoveries": 4.8,
        "clearances": 3.6,
        "fouls_won": 0.65,
        "dispossessed": 0.4,
        "fouls_committed": 0.95,
        "dribbled_past": 0.65,
        "saves": 0.0,
    },
    "MID": {
        "successful_passes": 42.0,
        "accurate_long_balls": 2.2,
        "line_breaking_passes": 5.2,
        "chances_created": 1.35,
        "big_chances_created": 0.20,
        "shots_on_target": 0.60,
        "successful_dribbles": 1.0,
        "duels_won": 4.8,
        "aerial_duels_won": 1.1,
        "tackles": 1.5,
        "interceptions": 0.9,
        "recoveries": 4.5,
        "clearances": 1.0,
        "fouls_won": 1.2,
        "dispossessed": 1.1,
        "fouls_committed": 1.1,
        "dribbled_past": 0.9,
        "saves": 0.0,
    },
    "FWD": {
        "successful_passes": 20.0,
        "accurate_long_balls": 0.7,
        "line_breaking_passes": 2.4,
        "chances_created": 1.1,
        "big_chances_created": 0.20,
        "shots_on_target": 1.05,
        "successful_dribbles": 1.0,
        "duels_won": 4.0,
        "aerial_duels_won": 1.4,
        "tackles": 0.6,
        "interceptions": 0.3,
        "recoveries": 2.4,
        "clearances": 0.5,
        "fouls_won": 1.3,
        "dispossessed": 1.4,
        "fouls_committed": 1.0,
        "dribbled_past": 0.5,
        "saves": 0.0,
    },
}

# Opta/Kickbase raw point weights per action (split into attacking/possession vs. defensive actions)
_PASS_WEIGHT_BY_POS: dict[Position, float] = {
    "GK": 0.45,
    "DEF": 0.45,
    "MID": 0.52,
    "FWD": 0.55,
}
_SOT_WEIGHT_BY_POS: dict[Position, float] = {
    "GK": 6.0,
    "DEF": 6.5,
    "MID": 6.5,
    "FWD": 7.5,
}

# Positional baseline total raw points per 90 (for Empirical Bayes prior below 270 min)
POS_PRIOR_RAW_P90: dict[Position, tuple[float, float]] = {
    # (attacking_possession_prior_p90, defensive_prior_p90)
    "GK": (22.0, 42.0),
    "DEF": (38.0, 34.0),
    "MID": (54.0, 18.0),
    "FWD": (46.0, 8.0),
}

BAYESIAN_MIN_THRESHOLD = 270.0


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _fmt_de(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _resolve_opponent_team_info(
    opponent_name: str | None,
    teams: dict[str, TeamInfo] | None,
) -> TeamInfo | None:
    if not opponent_name or not teams:
        return None
    direct = teams.get(opponent_name)
    if direct is not None:
        return direct
    target_g = normalize_name(opponent_name)
    target_s = normalize_ascii_simple(opponent_name)
    for key, info in teams.items():
        if (
            normalize_name(key) == target_g
            or normalize_name(info.team) == target_g
            or normalize_ascii_simple(info.team) == target_s
        ):
            return info
    return None


def _count_opponent_defensive_absences(opp_info: TeamInfo | None) -> int:
    if opp_info is None:
        return 0
    return sum(
        1 for u in opp_info.unavailable_players if u.position in ("DEF", "GK")
    )


def _opponent_had_englische_woche(
    opp_info: TeamInfo | None,
    next_bl_date: date | None,
    ref_date: date | None,
) -> bool:
    if opp_info is None or opp_info.last_match is None:
        return False
    try:
        last_dt = date.fromisoformat(opp_info.last_match.date)
    except ValueError:
        return False
    anchor = next_bl_date or ref_date
    if anchor is None:
        return False
    gap_days = (anchor - last_dt).days
    return 0 <= gap_days <= 4


def _compute_expected_minutes(
    *,
    raw: RawPlayerStats,
    health: PlayerHealth,
    workload: Workload,
    startelf_probability: int,
    team_matches_season: int,
) -> tuple[int, float, float, float]:
    """
    Step 1: Compute expected playing minutes (0..90), effective `p_start`, `p_sub`, and `minute_factor`.
    """
    if health.status == "SUSPENDED" or health.fit_for_next_bl_match == "NO":
        return 0, 0.0, 0.0, 0.0

    p_start = _clamp(startelf_probability / 100.0, 0.0, 0.98)
    is_doubtful = health.fit_for_next_bl_match == "MAYBE" or health.status == "DOUBTFUL"
    if is_doubtful:
        p_start *= 0.65

    # Typical minutes when starting (clamped to [60, 90], GK [80, 90])
    if raw.games > 0 and raw.minutes > 0:
        raw_avg = raw.minutes / raw.games
        if raw.starts >= 2:
            subs_count = max(0, raw.games - raw.starts)
            est_start = (raw.minutes - subs_count * 20.0) / raw.starts
            # Blend carefully so edge cases never drop below raw_avg
            avg_min_if_start = 0.65 * est_start + 0.35 * max(raw_avg, est_start)
        elif raw.starts == 1:
            avg_min_if_start = max(raw_avg, 68.0)
        else:
            avg_min_if_start = POS_DEFAULT_START_MINS[raw.position] - 4.0
        min_floor = 80.0 if raw.position == "GK" else 60.0
        avg_min_if_start = _clamp(avg_min_if_start, min_floor, 90.0)
    else:
        avg_min_if_start = POS_DEFAULT_START_MINS[raw.position]

    # Fatigue reduction on heavy 7-day workload without rest bonus
    if workload.minutes_last_7_days >= 170 and not workload.rest_bonus:
        fatigue_cut = 5.0 if raw.position in ("GK", "DEF") else 7.0
        avg_min_if_start = max(60.0, avg_min_if_start - fatigue_cut)

    # Substitute appearance probability for non-starters (0 for GK)
    if raw.position == "GK":
        p_sub = 0.0
    else:
        app_ratio = raw.games / max(1, team_matches_season)
        if raw.games == 0:
            sub_factor = 0.08
        elif app_ratio >= 0.45:
            sub_factor = 0.58
        elif app_ratio >= 0.20:
            sub_factor = 0.38
        else:
            sub_factor = 0.22
        if is_doubtful:
            sub_factor *= 0.70
        p_sub = (1.0 - p_start) * sub_factor

    avg_min_if_sub = 22.0
    expected_min_float = p_start * avg_min_if_start + p_sub * avg_min_if_sub
    expected_minutes = int(round(_clamp(expected_min_float, 0.0, 90.0)))
    minute_factor = expected_minutes / 90.0
    return expected_minutes, p_start, p_sub, minute_factor


def _compute_raw_points(
    *,
    raw: RawPlayerStats,
    performance: Performance,
    minute_factor: float,
    difficulty: int | None,
) -> tuple[float, float, float]:
    """
    Component 1: Expected raw points per match from Opta/FotMob actions per 90 min,
    with Empirical Bayes damping below 270 season minutes and matchup scaling.
    Returns `(raw_points, att_raw_p90_damped, def_raw_p90_damped)`.
    """
    pos = raw.position
    minutes = max(0, performance.minutes_played_season)
    details = performance.details
    pa = details.passing
    po = details.possession
    df = details.defending
    sh = details.shooting
    baselines = _METRIC_BASELINE_P90[pos]

    # Gentle quality scaler used ONLY to impute genuinely missing (`None`) individual metrics
    quality_scale = 0.75 + 0.50 * (performance.index_score / 100.0) if minutes > 0 else 0.75

    actual_90s = minutes / 90.0

    def _season_val(live_value: int | float | None, metric_key: str) -> float:
        if live_value is not None:
            return float(live_value)
        return baselines[metric_key] * quality_scale * actual_90s

    if minutes > 0:
        if pos == "GK":
            # Dedicated GK raw points directly from live FotMob Goalkeeping & Distribution stats
            gk = details.goalkeeping
            dist = details.distribution

            gk_passes = (
                dist.successful_passes
                if (dist is not None and dist.successful_passes is not None)
                else pa.successful_passes
            )
            gk_pass_acc = (
                dist.pass_accuracy_pct
                if (dist is not None and dist.pass_accuracy_pct is not None)
                else pa.successful_passes_pct
            )
            gk_long_balls = (
                dist.accurate_long_balls
                if (dist is not None and dist.accurate_long_balls is not None)
                else pa.accurate_long_balls
            )
            gk_saves = (
                gk.saves
                if (gk is not None and gk.saves is not None)
                else (raw.saves if raw.saves > 0 else None)
            )
            gk_gp = (
                gk.goals_prevented
                if (gk is not None and gk.goals_prevented is not None)
                else raw.goals_prevented
            )
            gk_high_claims = gk.high_claims if (gk is not None and gk.high_claims is not None) else None
            gk_sweeper = gk.acted_as_sweeper if (gk is not None and gk.acted_as_sweeper is not None) else None
            gk_errors = gk.errors_led_to_goal if (gk is not None and gk.errors_led_to_goal is not None) else None

            att_total = (
                _season_val(gk_passes, "successful_passes") * _PASS_WEIGHT_BY_POS["GK"]
                + _season_val(gk_long_balls, "accurate_long_balls") * 2.4
            )
            if gk_pass_acc is not None:
                acc_delta_p90 = _clamp((gk_pass_acc - 75.0) * 0.55, -6.0, 9.0)
                att_total += acc_delta_p90 * actual_90s

            def_total = (
                _season_val(gk_saves, "saves") * 10.5
                + _season_val(gk_high_claims, "high_claims") * 4.5
                + _season_val(gk_sweeper, "acted_as_sweeper") * 5.0
                - _season_val(gk_errors, "errors_led_to_goal") * 22.0
            )
            if gk_gp is not None:
                gp_p90 = _clamp(gk_gp / max(actual_90s, 1.0), -0.8, 0.8)
                def_total += gp_p90 * 18.0 * actual_90s
        else:
            # Attacking & possession raw actions (season totals)
            pass_w = _PASS_WEIGHT_BY_POS[pos]
            sot_w = _SOT_WEIGHT_BY_POS[pos]

            att_total = (
                _season_val(pa.successful_passes, "successful_passes") * pass_w
                + _season_val(pa.accurate_long_balls, "accurate_long_balls") * 2.1
                + _season_val(pa.line_breaking_passes, "line_breaking_passes") * 1.35
                + _season_val(pa.chances_created, "chances_created") * 5.2
                + _season_val(pa.big_chances_created, "big_chances_created") * 9.5
                + _season_val(sh.shots_on_target, "shots_on_target") * sot_w
                + _season_val(po.successful_dribbles, "successful_dribbles") * 3.4
                + _season_val(po.duels_won, "duels_won") * 1.8
                + _season_val(po.aerial_duels_won, "aerial_duels_won") * 1.6
                + _season_val(po.fouls_won, "fouls_won") * 1.5
                - _season_val(po.dispossessed, "dispossessed") * 2.4
            )

            # Pass accuracy bonus/malus (centered around 80% for outfield)
            if pa.successful_passes_pct is not None:
                acc_delta_p90 = _clamp((pa.successful_passes_pct - 80.0) * 0.55, -6.0, 9.0)
                att_total += acc_delta_p90 * actual_90s

            # Defensive raw actions (season totals)
            def_total = (
                _season_val(df.tackles, "tackles") * 2.8
                + _season_val(df.interceptions, "interceptions") * 3.2
                + _season_val(df.recoveries, "recoveries") * 1.2
                + _season_val(df.clearances, "clearances") * 2.0
                - _season_val(df.fouls_committed, "fouls_committed") * 2.0
                - _season_val(df.dribbled_past, "dribbled_past") * 2.4
            )

        # Empirical Bayes shrinkage toward positional baseline below 270 season minutes
        prior_mins = max(0.0, BAYESIAN_MIN_THRESHOLD - float(minutes))
        prior_90s = prior_mins / 90.0
        denom_90s = actual_90s + prior_90s

        att_prior_p90, def_prior_p90 = POS_PRIOR_RAW_P90[pos]
        att_raw_p90 = (att_total + att_prior_p90 * prior_90s) / denom_90s
        def_raw_p90 = (def_total + def_prior_p90 * prior_90s) / denom_90s
    else:
        att_prior_p90, def_prior_p90 = POS_PRIOR_RAW_P90[pos]
        att_raw_p90 = att_prior_p90 * 0.85
        def_raw_p90 = def_prior_p90 * 0.85

    # Matchup adjustment:
    # - Against weaker teams (diff 1-2): more possession/passing/chances (+5% .. +10%)
    # - Against top teams (diff 4-5): offensive volume drops (-5% .. -10%), while DEF/GK defensive actions rise
    diff = difficulty if difficulty is not None else 3
    att_mult_map = {1: 1.10, 2: 1.05, 3: 1.00, 4: 0.95, 5: 0.90}
    if pos in ("DEF", "GK"):
        def_mult_map = {1: 0.94, 2: 0.97, 3: 1.00, 4: 1.07, 5: 1.14}
        att_mult = {1: 1.08, 2: 1.04, 3: 1.00, 4: 0.96, 5: 0.92}[diff]
        def_mult = def_mult_map[diff]
    else:
        att_mult = att_mult_map[diff]
        def_mult = {1: 0.96, 2: 0.98, 3: 1.00, 4: 1.02, 5: 1.04}[diff]

    raw_p90_adjusted = max(0.0, att_raw_p90 * att_mult + def_raw_p90 * def_mult)
    raw_points = raw_p90_adjusted * minute_factor
    return raw_points, att_raw_p90, def_raw_p90


def _compute_scorer_points(
    *,
    raw: RawPlayerStats,
    performance: Performance,
    minute_factor: float,
    difficulty: int | None,
    is_home: bool | None,
    opp_def_absences: int,
    opp_englische_woche: bool,
) -> tuple[float, float, float, float]:
    """
    Component 2: Expected Goal & Assist points (`scorer_points`).
    Returns `(scorer_points, xg_per_90_damped, xa_per_90_damped, offensive_mult)`.
    """
    pos = raw.position
    minutes = max(0, performance.minutes_played_season)

    # Use live xG / xA; only fall back to goals/assists if expected metrics are genuinely absent
    xg_total = performance.xg
    if xg_total == 0.0 and performance.goals_actual > 0 and performance.details.shooting.xg is None:
        xg_total = performance.goals_actual * 0.85

    xa_total = performance.xa
    if xa_total == 0.0 and performance.assists_actual > 0 and performance.details.passing.xa is None:
        xa_total = performance.assists_actual * 0.85

    prior_xg = POS_PRIOR_XG_P90[pos]
    prior_xa = POS_PRIOR_XA_P90[pos]

    if minutes > 0:
        actual_90s = minutes / 90.0
        prior_90s = max(0.0, BAYESIAN_MIN_THRESHOLD - float(minutes)) / 90.0
        denom_90s = actual_90s + prior_90s
        xg_p90 = (xg_total + prior_xg * prior_90s) / denom_90s
        xa_p90 = (xa_total + prior_xa * prior_90s) / denom_90s
    else:
        xg_p90 = prior_xg * 0.70
        xa_p90 = prior_xa * 0.70

    if performance.set_piece_taker:
        xg_p90 *= 1.10
        xa_p90 *= 1.10

    diff_mult = DIFFICULTY_OFFENSIVE_MULT.get(difficulty or 3, 1.00)
    home_mult = 1.08 if is_home is True else (0.94 if is_home is False else 1.00)
    abs_mult = 1.06 if opp_def_absences >= 2 else 1.00
    ew_mult = 1.04 if opp_englische_woche else 1.00
    offensive_mult = diff_mult * home_mult * abs_mult * ew_mult

    goal_val = GOAL_POINTS_BY_POSITION[pos]
    scorer_points = (xg_p90 * goal_val + xa_p90 * ASSIST_POINTS) * offensive_mult * minute_factor
    return scorer_points, xg_p90, xa_p90, offensive_mult


def _compute_team_clean_sheet_bonus(
    *,
    position: Position,
    p_start: float,
    p_sub: float,
    minute_factor: float,
    difficulty: int | None,
    is_home: bool | None,
    opp_englische_woche: bool,
) -> tuple[float, float, float]:
    """
    Component 3: Expected appearance + team result (+20/-10) + Clean Sheet bonus - goals conceded malus.
    Returns `(team_clean_sheet_bonus, p_cs, xga)`.
    """
    if difficulty is not None and is_home is not None:
        p_win, p_draw, p_loss, p_cs, xga = MATCH_OUTCOME_TABLE.get(
            (difficulty, is_home), NEUTRAL_MATCH_OUTCOME
        )
    else:
        p_win, p_draw, p_loss, p_cs, xga = NEUTRAL_MATCH_OUTCOME

    if opp_englische_woche:
        p_cs = min(0.60, p_cs + 0.03)
        xga = max(0.50, xga * 0.94)

    # Appearance bonus (+15 start, +5 sub)
    appearance_pts = p_start * 15.0 + p_sub * 5.0

    # Team result (+20 win, +5 draw, -10 loss), scaled by minute share
    result_pts = (p_win * 20.0 + p_draw * 5.0 + p_loss * (-10.0)) * minute_factor

    # Position-dependent Clean Sheet bonus (GK +30, DEF +20, MID +10, FWD 0)
    cs_val = CLEAN_SHEET_BONUS_BY_POS[position]
    cs_pts = p_cs * cs_val * (0.75 * p_start + 0.25 * minute_factor)

    # Goals conceded penalty (GK/DEF much stronger than MID/FWD)
    gc_malus = GOALS_CONCEDED_MALUS_BY_POS[position]
    gc_pts = -xga * gc_malus * minute_factor

    total = appearance_pts + result_pts + cs_pts + gc_pts
    return total, p_cs, xga


def _compute_risk_adjustment(
    *,
    raw: RawPlayerStats,
    performance: Performance,
    health: PlayerHealth,
    workload: Workload,
    minute_factor: float,
) -> tuple[float, float]:
    """
    Component 4: Expected card deductions (-15 yellow, -80 red), fatigue & doubtful-fitness risk.
    Returns `(risk_adjustment, expected_yellows_p90)`.
    """
    pos = raw.position
    minutes = max(0, performance.minutes_played_season)
    yellows = (
        performance.details.discipline.yellow_cards
        if performance.details.discipline.yellow_cards is not None
        else raw.yellow_cards
    )
    reds = (
        performance.details.discipline.red_cards
        if performance.details.discipline.red_cards is not None
        else raw.red_cards
    )

    prior_y = POS_PRIOR_YELLOW_P90[pos]
    prior_r = POS_PRIOR_RED_P90[pos]

    if minutes > 0:
        actual_90s = minutes / 90.0
        prior_90s = max(0.0, BAYESIAN_MIN_THRESHOLD - float(minutes)) / 90.0
        denom_90s = actual_90s + prior_90s
        y_p90 = _clamp((yellows + prior_y * prior_90s) / denom_90s, 0.0, 0.65)
        r_p90 = _clamp((reds + prior_r * prior_90s) / denom_90s, 0.0, 0.15)
    else:
        y_p90 = prior_y
        r_p90 = prior_r

    card_penalty = -(y_p90 * 15.0 + r_p90 * 80.0) * minute_factor

    fatigue_penalty = 0.0
    if not workload.rest_bonus:
        if workload.risk_level == "HIGH":
            fatigue_penalty = -6.0 * minute_factor
        elif workload.risk_level == "MEDIUM":
            fatigue_penalty = -2.0 * minute_factor

    doubtful_penalty = -3.0 if (health.fit_for_next_bl_match == "MAYBE" or health.status == "DOUBTFUL") else 0.0

    total_risk = card_penalty + fatigue_penalty + doubtful_penalty
    return total_risk, y_p90


def _compute_confidence(
    *,
    health: PlayerHealth,
    performance: Performance,
    startelf_probability: int,
    expected_minutes: int,
) -> PredictionConfidence:
    if health.status == "SUSPENDED":
        return "HIGH"
    if health.fit_for_next_bl_match == "NO":
        return "HIGH" if (health.estimated_days_out or 0) >= 14 else "MEDIUM"
    if (
        health.fit_for_next_bl_match == "MAYBE"
        or health.status == "DOUBTFUL"
        or performance.minutes_played_season < 180
        or performance.data_source == "fallback"
    ):
        return "LOW"
    if (
        health.fit_for_next_bl_match == "YES"
        and performance.minutes_played_season >= 360
        and (startelf_probability >= 75 or startelf_probability <= 15)
        and performance.data_source in ("fotmob", "mixed")
    ):
        return "HIGH"
    if expected_minutes == 0:
        return "MEDIUM"
    return "MEDIUM"


def _build_German_factors(
    *,
    position: Position,
    health: PlayerHealth,
    workload: Workload,
    performance: Performance,
    startelf_probability: int,
    expected_minutes: int,
    next_match: UpcomingBundesligaMatch | None,
    raw_points: float,
    scorer_points: float,
    xg_p90: float,
    offensive_mult: float,
    p_cs: float,
    opp_def_absences: int,
    opp_englische_woche: bool,
    yellows_p90: float,
) -> list[str]:
    """Produce 3 to 5 concise German driver bullets explaining the matchday prediction."""
    factors: list[str] = []

    # Case 1: Ruled out (suspended / injured NO)
    if expected_minutes == 0:
        if health.status == "SUSPENDED":
            reason = health.reason or "Sperre"
            factors.append(f"Gesperrt ({reason}) – 0 erw. Minuten am nächsten Spieltag")
        else:
            reason = health.reason or "Verletzung"
            factors.append(f"Ausfall erwartet ({reason}) – 0 erw. Minuten")

        if next_match is not None:
            venue = "Heim" if next_match.is_home else "Auswärts"
            factors.append(
                f"Nächstes Spiel: ST {next_match.matchday} ({venue} vs. {next_match.opponent})"
            )
        else:
            factors.append("Kein Einsatz am kommenden Bundesliga-Spieltag prognostiziert")

        if health.expected_return:
            factors.append(f"Erwartete Rückkehr: {health.expected_return}")
        else:
            factors.append(health.prognosis_note)
        return factors[:5]

    # Case 2: Available / Doubtful player
    # 1. Playing time & Startelf outlook
    if health.fit_for_next_bl_match == "MAYBE" or health.status == "DOUBTFUL":
        reason = health.reason or "angeschlagen"
        factors.append(f"Fraglich ({reason}) – Startelf-Chance gedämpft (~{expected_minutes} erw. Min.)")
    elif startelf_probability >= 80:
        factors.append(f"Gesetzter Stammspieler (~{expected_minutes} erw. Min., {startelf_probability} % Startelf)")
    elif startelf_probability >= 50:
        factors.append(f"Startelf-Kandidat (~{expected_minutes} erw. Min., {startelf_probability} % Startelf)")
    else:
        factors.append(f"Joker-/Bankrolle (~{expected_minutes} erw. Min., {startelf_probability} % Startelf)")

    # 2. Matchup & opponent difficulty
    if next_match is not None:
        venue = "Heimspiel" if next_match.is_home else "Auswärtsspiel"
        diff = next_match.difficulty
        if diff <= 2:
            pct_boost = int(round((offensive_mult - 1.0) * 100))
            boost_txt = f", +{pct_boost} % Offensiv-Faktor" if pct_boost > 0 else ""
            factors.append(f"Günstiges {venue} vs. {next_match.opponent} ({diff}/5{boost_txt})")
        elif diff >= 4:
            factors.append(f"Schweres {venue} vs. {next_match.opponent} (Schwierigkeit {diff}/5)")
        else:
            factors.append(f"Ausgeglichenes {venue} vs. {next_match.opponent} ({diff}/5)")

    # 3. Opponent tactical weaknesses (defensive absences or Englische Woche)
    if opp_def_absences >= 2:
        factors.append(f"Gegner-Defensive geschwächt ({opp_def_absences} Abwehr-/TW-Ausfälle, +6 %)")
    elif opp_englische_woche:
        factors.append("Gegner nach Englischer Woche (≤ 4 Tage Pause, +4 % Offensiv-Vorteil)")

    # 4. Main scoring driver (scorer upside vs. raw-point floor vs. clean sheet)
    if position == "GK":
        gk_det = performance.details.goalkeeping
        gp_note = ""
        if gk_det is not None and gk_det.goals_prevented is not None:
            sign = "+" if gk_det.goals_prevented > 0 else ""
            gp_note = f", {sign}{_fmt_de(gk_det.goals_prevented)} Tore verh."
        factors.append(
            f"TW-Profil: ~{round(raw_points)} Roh-Pkt. (Paraden/Strafraum/Pässe{gp_note}) & {round(p_cs * 100)} % Zu-Null"
        )
    elif scorer_points >= 35.0:
        sp_tag = " inkl. Standard-Bonus" if performance.set_piece_taker else ""
        factors.append(
            f"Hohes Scorer-Potenzial ({_fmt_de(xg_p90)} xG/90 → ~{round(scorer_points)} Scorer-Pkt.{sp_tag})"
        )
    elif raw_points >= 65.0:
        sp_tag = " & Standard-Schütze" if performance.set_piece_taker else ""
        factors.append(f"Starke Rohpunkte-Basis (~{round(raw_points)} Pkt.{sp_tag})")
    elif position == "DEF" and p_cs >= 0.34:
        factors.append(
            f"Solide Abwehr-Basis (~{round(raw_points)} Roh-Pkt., {round(p_cs * 100)} % Zu-Null-Chance)"
        )
    else:
        factors.append(
            f"Basis-Ertrag: ~{round(raw_points)} Roh-Pkt. + ~{round(scorer_points)} erw. Scorer-Pkt."
        )

    # 5. Risk, workload or small-sample hint (keeps factor list at 3–5 bullets)
    if workload.rest_bonus:
        factors.append("Schonungs-Bonus unter der Woche stützt Frische & Einsatzdauer")
    elif workload.risk_level == "HIGH":
        factors.append(
            f"Hohe 7-Tage-Belastung ({workload.minutes_last_7_days} Min.) – Rotations-/Müdigkeitsabzug"
        )
    elif performance.minutes_played_season < 270:
        factors.append(
            f"Geringe Stichprobe ({performance.minutes_played_season} Min.) – Werte Richtung Positions-Schnitt gedämpft"
        )
    elif performance.set_piece_taker and len(factors) < 4:
        factors.append("Standard-Schütze (+10 % auf erwartete Tor- & Vorlagen-Werte)")
    elif yellows_p90 >= 0.28 and len(factors) < 5:
        factors.append(f"Erhöhtes Kartenrisiko ({_fmt_de(yellows_p90)} Gelbe/90)")

    # Guarantee at least 3 factors
    if len(factors) < 3:
        factors.append(
            f"Datenbasis: {performance.matches_played_season} Sp., {performance.minutes_played_season} Min. ({performance.data_source})"
        )

    return factors[:5]


def predict_matchday_points(
    *,
    raw: RawPlayerStats,
    performance: Performance,
    health: PlayerHealth,
    workload: Workload,
    startelf_probability: int,
    upcoming_bl: list[UpcomingBundesligaMatch],
    teams: dict[str, TeamInfo] | None = None,
    team_matches_season: int = 10,
    next_bl_date: date | None = None,
    ref_date: date | None = None,
) -> MatchdayPrediction:
    """Compute realistic next-Bundesliga-matchday Kickbase points prediction & transparent breakdown."""
    next_match = upcoming_bl[0] if upcoming_bl else None
    next_matchday = next_match.matchday if next_match else None
    next_opponent = next_match.opponent if next_match else None
    is_home = next_match.is_home if next_match else None
    difficulty = next_match.difficulty if next_match else None

    opp_info = _resolve_opponent_team_info(next_opponent, teams)
    opp_def_absences = _count_opponent_defensive_absences(opp_info)
    opp_englische_woche = _opponent_had_englische_woche(opp_info, next_bl_date, ref_date)

    # Step 1: Expected minutes (hard 0 for suspended or ruled-out injured players)
    expected_minutes, p_start, p_sub, minute_factor = _compute_expected_minutes(
        raw=raw,
        health=health,
        workload=workload,
        startelf_probability=startelf_probability,
        team_matches_season=team_matches_season,
    )

    confidence = _compute_confidence(
        health=health,
        performance=performance,
        startelf_probability=startelf_probability,
        expected_minutes=expected_minutes,
    )

    if expected_minutes == 0:
        factors = _build_German_factors(
            position=raw.position,
            health=health,
            workload=workload,
            performance=performance,
            startelf_probability=startelf_probability,
            expected_minutes=0,
            next_match=next_match,
            raw_points=0.0,
            scorer_points=0.0,
            xg_p90=0.0,
            offensive_mult=1.0,
            p_cs=0.0,
            opp_def_absences=opp_def_absences,
            opp_englische_woche=opp_englische_woche,
            yellows_p90=0.0,
        )
        return MatchdayPrediction(
            expected_points=0,
            range_low=0,
            range_high=0,
            expected_minutes=0,
            confidence=confidence,
            next_matchday=next_matchday,
            next_opponent=next_opponent,
            is_home=is_home,
            opponent_difficulty=difficulty,
            breakdown=PredictionBreakdown(
                raw_points=0.0,
                scorer_points=0.0,
                team_clean_sheet_bonus=0.0,
                risk_adjustment=0.0,
            ),
            factors=factors,
        )

    # Step 2: 4 Kickbase scoring components
    raw_points, _, _ = _compute_raw_points(
        raw=raw,
        performance=performance,
        minute_factor=minute_factor,
        difficulty=difficulty,
    )

    scorer_points, xg_p90, xa_p90, offensive_mult = _compute_scorer_points(
        raw=raw,
        performance=performance,
        minute_factor=minute_factor,
        difficulty=difficulty,
        is_home=is_home,
        opp_def_absences=opp_def_absences,
        opp_englische_woche=opp_englische_woche,
    )

    team_cs_bonus, p_cs, xga = _compute_team_clean_sheet_bonus(
        position=raw.position,
        p_start=p_start,
        p_sub=p_sub,
        minute_factor=minute_factor,
        difficulty=difficulty,
        is_home=is_home,
        opp_englische_woche=opp_englische_woche,
    )

    risk_adjustment, yellows_p90 = _compute_risk_adjustment(
        raw=raw,
        performance=performance,
        health=health,
        workload=workload,
        minute_factor=minute_factor,
    )

    # Round components cleanly for transparent breakdown
    raw_r = round(raw_points, 1)
    scorer_r = round(scorer_points, 1)
    team_cs_r = round(team_cs_bonus, 1)
    risk_r = round(risk_adjustment, 1)

    total_float = raw_r + scorer_r + team_cs_r + risk_r
    expected_points = int(round(_clamp(total_float, -20.0, 260.0)))

    # Floor (range_low): no scorer + tough game / team loss + card risk
    gc_malus = GOALS_CONCEDED_MALUS_BY_POS[raw.position]
    cs_val = CLEAN_SHEET_BONUS_BY_POS[raw.position]
    goal_val = GOAL_POINTS_BY_POSITION[raw.position]

    worst_appearance = (15.0 if p_start >= 0.70 else (5.0 if (p_start + p_sub) >= 0.55 else 0.0))
    worst_team_delta = (
        worst_appearance
        - 10.0 * minute_factor
        - (xga + 0.9) * gc_malus * minute_factor
    )
    floor_float = raw_points * 0.72 + worst_team_delta + risk_adjustment * 1.4
    if p_start < 0.45:
        # Non-starters carry genuine 0-min / brief-cameo downside
        floor_float *= _clamp(0.45 + p_start, 0.35, 0.90)

    # Ceiling (range_high): strong raw volume + scorer / save upside + win + clean sheet
    upside_mf = max(minute_factor, 0.75 if p_start >= 0.55 else min(0.70, minute_factor + 0.25))
    best_team_delta = (
        15.0
        + 20.0 * upside_mf
        + (cs_val if cs_val > 0 and p_start >= 0.30 else 0.0)
    )
    if raw.position == "GK":
        scorer_upside = 28.0 * upside_mf
    else:
        # Calibrated single-match scorer ceiling based on attacking threat
        if xg_p90 >= 0.40:
            base_upside = goal_val * 1.15 + ASSIST_POINTS * 0.45
        elif xg_p90 >= 0.20 or xa_p90 >= 0.20:
            base_upside = goal_val * 0.85 + ASSIST_POINTS * 0.35
        elif xg_p90 >= 0.08 or xa_p90 >= 0.08:
            base_upside = goal_val * 0.50 + ASSIST_POINTS * 0.25
        else:
            base_upside = goal_val * 0.25
        scorer_upside = max(scorer_points * 1.75, base_upside * offensive_mult * upside_mf)

    ceil_float = raw_points * 1.20 + scorer_upside + best_team_delta

    range_low = int(round(_clamp(floor_float, -50.0, float(expected_points))))
    range_high = int(round(_clamp(ceil_float, float(expected_points), 350.0)))

    # Ensure strictly sensible spread for active players
    if range_low > expected_points:
        range_low = expected_points
    if range_high < expected_points:
        range_high = expected_points

    factors = _build_German_factors(
        position=raw.position,
        health=health,
        workload=workload,
        performance=performance,
        startelf_probability=startelf_probability,
        expected_minutes=expected_minutes,
        next_match=next_match,
        raw_points=raw_r,
        scorer_points=scorer_r,
        xg_p90=xg_p90,
        offensive_mult=offensive_mult,
        p_cs=p_cs,
        opp_def_absences=opp_def_absences,
        opp_englische_woche=opp_englische_woche,
        yellows_p90=yellows_p90,
    )

    return MatchdayPrediction(
        expected_points=expected_points,
        range_low=range_low,
        range_high=range_high,
        expected_minutes=expected_minutes,
        confidence=confidence,
        next_matchday=next_matchday,
        next_opponent=next_opponent,
        is_home=is_home,
        opponent_difficulty=difficulty,
        breakdown=PredictionBreakdown(
            raw_points=raw_r,
            scorer_points=scorer_r,
            team_clean_sheet_bonus=team_cs_r,
            risk_adjustment=risk_r,
        ),
        factors=factors,
    )
