"""
Kickbase scoring engine (schema_version 2.0 — 100 % live season stats, no Kickbase point estimates):
A. Workload, rotation risk & "Schonungs-Bonus"
B. Startelf probability (0-98)
C. Position-relative 5-category scores (`shooting`, `passing`, `possession`,
   `defending`, `discipline`) normalized per 90 min with <180 min damping & strict position-weighted
   dynamic redistribution for missing `null` categories -> `index_score` (0-100) + `category_weights` + Luck-Check
D. Opponent difficulty (next 4 Bundesliga matches)
E. Weighted Buy-Score (0-100), Verdict (`BUY` / `WATCH` / `AVOID`) & German summary_reason
F. Multi-stage Kickbase Matchday Points Prediction (`prediction`)
"""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone
from statistics import mean, pstdev
from typing import Callable

from src.collectors.context_collector import ContextBundle
from src.config import POSITION_CATEGORY_WEIGHTS, SCORING_WEIGHTS, VERDICT_THRESHOLDS
from src.models import (
    CategoryScores,
    CategoryWeights,
    CompetitionLevel,
    CompetitionStatus,
    LuckStatus,
    Performance,
    PlayerAvailability,
    PlayerContext,
    PlayerHealth,
    PlayerRecord,
    Position,
    PredictedXiStatus,
    PressItem,
    RawPlayerStats,
    RecentMatch,
    Recommendation,
    RiskLevel,
    ScheduleBundle,
    TeamInfo,
    TeamUnavailablePlayer,
    Verdict,
    Workload,
)
from src.processors.injury_prognosis import compute_player_health
from src.processors.points_predictor import predict_matchday_points
from src.utils.matching import make_short_name, normalize_ascii_simple, normalize_name, player_match_key

CATEGORY_NAMES: tuple[str, ...] = (
    "shooting",
    "passing",
    "possession",
    "defending",
    "discipline",
)

GK_CATEGORY_NAMES: tuple[str, ...] = (
    "goalkeeping",
    "distribution",
    "discipline",
)

# Metric specification: (extractor(raw, mins_90) -> float | None, weight, higher_is_better, ref_high_for_single_player)
MetricSpec = tuple[Callable[[RawPlayerStats, float], float | None], float, bool, float]


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _clamp_int(value: float, low: int, high: int) -> int:
    return int(round(_clamp(value, float(low), float(high))))


def _p90(value: int | float | None, mins_90: float) -> float | None:
    if value is None or mins_90 <= 0:
        return None
    return float(value) / mins_90


def _direct(value: int | float | None, _mins_90: float) -> float | None:
    if value is None:
        return None
    return float(value)


def _metric_specs_by_category(pos: Position) -> dict[str, list[MetricSpec]]:
    """
    Defines live per-90 / rate metrics per category.
    Only non-None live values participate; missing values stay excluded (never faked as 0).
    """
    shooting: list[MetricSpec] = [
        (lambda r, m: _p90(r.performance_details.shooting.xg, m), 0.28, True, 0.65),
        (lambda r, m: _p90(r.performance_details.shooting.xgot, m), 0.20, True, 0.65),
        (lambda r, m: _p90(r.performance_details.shooting.non_penalty_xg, m), 0.14, True, 0.55),
        (lambda r, m: _p90(r.performance_details.shooting.goals, m), 0.16, True, 0.65),
        (lambda r, m: _p90(r.performance_details.shooting.shots, m), 0.10, True, 3.5),
        (lambda r, m: _p90(r.performance_details.shooting.shots_on_target, m), 0.08, True, 1.5),
        (lambda r, m: _p90(r.performance_details.shooting.headed_shots, m), 0.04, True, 0.8),
    ]

    passing: list[MetricSpec] = [
        (lambda r, m: _p90(r.performance_details.passing.xa, m), 0.20, True, 0.35),
        (lambda r, m: _p90(r.performance_details.passing.assists, m), 0.10, True, 0.35),
        (lambda r, m: _p90(r.performance_details.passing.chances_created, m), 0.16, True, 2.5),
        (lambda r, m: _p90(r.performance_details.passing.big_chances_created, m), 0.10, True, 0.5),
        (lambda r, m: _p90(r.performance_details.passing.line_breaking_passes, m), 0.14, True, 10.0),
        (lambda r, m: _p90(r.performance_details.passing.successful_passes, m), 0.10, True, 60.0),
        (lambda r, m: _direct(r.performance_details.passing.successful_passes_pct, m), 0.10, True, 90.0),
        (lambda r, m: _p90(r.performance_details.passing.accurate_long_balls, m), 0.04, True, 5.0),
        (lambda r, m: _direct(r.performance_details.passing.accurate_long_balls_pct, m), 0.02, True, 70.0),
        (lambda r, m: _p90(r.performance_details.passing.successful_crosses, m), 0.02, True, 2.0),
        (lambda r, m: _direct(r.performance_details.passing.successful_crosses_pct, m), 0.02, True, 40.0),
    ]

    possession: list[MetricSpec] = [
        (lambda r, m: _p90(r.performance_details.possession.duels_won, m), 0.18, True, 7.0),
        (lambda r, m: _direct(r.performance_details.possession.duels_won_pct, m), 0.14, True, 65.0),
        (lambda r, m: _p90(r.performance_details.possession.successful_dribbles, m), 0.14, True, 2.5),
        (lambda r, m: _direct(r.performance_details.possession.successful_dribbles_pct, m), 0.08, True, 70.0),
        (lambda r, m: _p90(r.performance_details.possession.touches, m), 0.12, True, 80.0),
        (lambda r, m: _p90(r.performance_details.possession.touches_in_opp_box, m), 0.12, True, 6.0),
        (lambda r, m: _p90(r.performance_details.possession.aerial_duels_won, m), 0.06, True, 3.0),
        (lambda r, m: _direct(r.performance_details.possession.aerial_duels_won_pct, m), 0.06, True, 65.0),
        (lambda r, m: _p90(r.performance_details.possession.fouls_won, m), 0.05, True, 2.5),
        (lambda r, m: _p90(r.performance_details.possession.dispossessed, m), 0.05, False, 2.5),
    ]

    if pos == "GK":
        defending: list[MetricSpec] = [
            (lambda r, m: _direct(r.save_percentage, m), 0.30, True, 78.0),
            (lambda r, m: _p90(r.goals_prevented, m), 0.25, True, 0.35),
            (lambda r, m: _p90(r.saves if r.saves > 0 else None, m), 0.15, True, 4.0),
            (lambda r, m: _p90(r.performance_details.defending.clean_sheets, m), 0.15, True, 0.45),
            (lambda r, m: _p90(r.performance_details.defending.goals_conceded_on_pitch, m), 0.15, False, 2.2),
        ]
    else:
        defending = [
            (lambda r, m: _p90(r.performance_details.defending.defensive_contributions, m), 0.20, True, 10.0),
            (lambda r, m: _p90(r.performance_details.defending.tackles, m), 0.14, True, 2.5),
            (lambda r, m: _p90(r.performance_details.defending.interceptions, m), 0.14, True, 2.0),
            (lambda r, m: _p90(r.performance_details.defending.recoveries, m), 0.14, True, 7.0),
            (lambda r, m: _p90(r.performance_details.defending.clearances, m), 0.09, True, 5.0),
            (lambda r, m: _p90(r.performance_details.defending.possession_won_final_3rd, m), 0.07, True, 1.2),
            (lambda r, m: _p90(r.performance_details.defending.clean_sheets, m), 0.06, True, 0.4),
            (lambda r, m: _p90(r.performance_details.defending.goals_conceded_on_pitch, m), 0.05, False, 2.2),
            (lambda r, m: _p90(r.performance_details.defending.xg_against_on_pitch, m), 0.05, False, 2.2),
            (lambda r, m: _p90(r.performance_details.defending.dribbled_past, m), 0.03, False, 2.0),
            (lambda r, m: _p90(r.performance_details.defending.fouls_committed, m), 0.03, False, 2.2),
        ]

    discipline: list[MetricSpec] = [
        (lambda r, m: _p90(r.performance_details.discipline.yellow_cards, m), 0.70, False, 0.45),
        (lambda r, m: _p90(r.performance_details.discipline.red_cards, m), 0.30, False, 0.15),
    ]

    return {
        "shooting": shooting,
        "passing": passing,
        "possession": possession,
        "defending": defending,
        "discipline": discipline,
    }


def _percentile_z_score(
    value: float,
    population: list[float],
    higher_is_better: bool,
    ref_high: float,
) -> float:
    """
    Combine cohort percentile rank and clamped Z-score into a smooth 0..100 score.
    Falls back cleanly to a domain reference scale when cohort size < 3 (e.g. unit tests).
    """
    if len(population) < 3:
        ratio = _clamp(value / max(ref_high, 0.01), 0.0, 1.25)
        base = _clamp(ratio * 80.0, 5.0, 98.0)
        return base if higher_is_better else _clamp(100.0 - base, 5.0, 98.0)

    n = len(population)
    less = sum(1 for x in population if x < value)
    equal = sum(1 for x in population if x == value)
    pct_rank = ((less + 0.5 * equal) / n) * 100.0

    mu = mean(population)
    sd = pstdev(population)
    if sd > 1e-9:
        z = (value - mu) / sd
        z_score = _clamp(50.0 + z * 18.0, 2.0, 98.0)
    else:
        z_score = 50.0

    blended = 0.55 * pct_rank + 0.45 * z_score
    return blended if higher_is_better else (100.0 - blended)


def _compute_weighted_category_index_exact(
    category_scores: CategoryScores,
    position: Position,
) -> tuple[float, CategoryWeights]:
    """
    Internal float-precision weighted combination:
    - Outfield (`DEF`, `MID`, `FWD`): 5 active categories (`shooting`, `passing`, `possession`,
      `defending`, `discipline`). `goalkeeping` and `distribution` remain `None`.
    - Goalkeeper (`GK`): 3 dedicated GK categories (`goalkeeping` 70%, `distribution` 20%,
      `discipline` 10%). Outfield weights remain `0`.
    """
    base_weights = POSITION_CATEGORY_WEIGHTS[position]
    score_map = category_scores.model_dump()

    if position == "GK":
        active: dict[str, tuple[float, float]] = {}
        for cat_name in GK_CATEGORY_NAMES:
            base_w = float(base_weights.get(cat_name, 0.0))
            val = score_map.get(cat_name)
            if base_w > 0.0 and val is not None:
                active[cat_name] = (float(val), base_w)

        if not active:
            return 0.0, CategoryWeights(goalkeeping=0, distribution=0, discipline=0)

        total_base_weight = sum(w for _, w in active.values())
        weighted_sum = sum(score * (w / total_base_weight) for score, w in active.values())

        exact_pcts = {cat: (w / total_base_weight) * 100.0 for cat, (_, w) in active.items()}
        gk_int_weights: dict[str, int] = {cat: 0 for cat in GK_CATEGORY_NAMES}
        for cat, pct in exact_pcts.items():
            gk_int_weights[cat] = int(math.floor(pct + 1e-12))

        remainder = 100 - sum(gk_int_weights.values())
        if remainder > 0:
            ranked = sorted(
                exact_pcts.keys(),
                key=lambda c: (exact_pcts[c] - gk_int_weights[c], active[c][1]),
                reverse=True,
            )
            for cat in ranked[:remainder]:
                gk_int_weights[cat] += 1

        return _clamp(weighted_sum, 0.0, 100.0), CategoryWeights(
            shooting=0,
            passing=0,
            possession=0,
            defending=0,
            discipline=gk_int_weights["discipline"],
            goalkeeping=gk_int_weights["goalkeeping"],
            distribution=gk_int_weights["distribution"],
        )

    active = {}
    for cat_name in CATEGORY_NAMES:
        base_w = float(base_weights.get(cat_name, 0.0))
        val = score_map.get(cat_name)
        if base_w > 0.0 and val is not None:
            active[cat_name] = (float(val), base_w)

    if not active:
        return 0.0, CategoryWeights()

    total_base_weight = sum(w for _, w in active.values())
    weighted_sum = sum(score * (w / total_base_weight) for score, w in active.values())

    # Convert effective weights to exact integer percentages summing to 100 (Largest Remainder Method)
    exact_pcts = {cat: (w / total_base_weight) * 100.0 for cat, (_, w) in active.items()}
    int_weights: dict[str, int] = {cat: 0 for cat in CATEGORY_NAMES}
    for cat, pct in exact_pcts.items():
        int_weights[cat] = int(math.floor(pct + 1e-12))

    remainder = 100 - sum(int_weights.values())
    if remainder > 0:
        ranked = sorted(
            exact_pcts.keys(),
            key=lambda c: (exact_pcts[c] - int_weights[c], active[c][1]),
            reverse=True,
        )
        for cat in ranked[:remainder]:
            int_weights[cat] += 1

    return _clamp(weighted_sum, 0.0, 100.0), CategoryWeights(**int_weights)


def compute_gk_category_scores(raw: RawPlayerStats) -> CategoryScores:
    """
    Compute dedicated 3-category goalkeeper scores (`goalkeeping`, `distribution`, `discipline`)
    from live FotMob goalkeeper metrics with <270 min sample damping and direct error penalty.
    Outfield category scores (`shooting`, `passing`, `possession`, `defending`) stay `None`.
    """
    minutes = max(0, raw.minutes)
    matches = max(0, raw.games)
    if minutes <= 0 or matches <= 0:
        return CategoryScores()

    details = raw.performance_details
    gk = details.goalkeeping
    dist = details.distribution
    disc = details.discipline

    mins_90 = max(minutes, 90) / 90.0
    sample_damp = 1.0 if minutes >= 270 else _clamp(0.45 + 0.55 * (minutes / 270.0), 0.45, 1.0)

    # Resolve live GK values (prefer dedicated GoalkeepingDetails, fall back to top-level/legacy fields only if present)
    saves = gk.saves if (gk and gk.saves is not None) else (raw.saves if raw.saves > 0 else None)
    save_pct = gk.save_percentage if (gk and gk.save_percentage is not None) else raw.save_percentage
    goals_conceded = (
        gk.goals_conceded
        if (gk and gk.goals_conceded is not None)
        else details.defending.goals_conceded_on_pitch
    )
    goals_prevented = (
        gk.goals_prevented
        if (gk and gk.goals_prevented is not None)
        else raw.goals_prevented
    )
    clean_sheets = (
        gk.clean_sheets
        if (gk and gk.clean_sheets is not None)
        else details.defending.clean_sheets
    )
    errors_led_to_goal = gk.errors_led_to_goal if (gk and gk.errors_led_to_goal is not None) else None
    acted_as_sweeper = gk.acted_as_sweeper if (gk and gk.acted_as_sweeper is not None) else None
    high_claims = gk.high_claims if (gk and gk.high_claims is not None) else None

    # 1. `goalkeeping` (base weight 70%):
    #    - goals_prevented / 90' (35%): 0.0 ≈ 60, +0.25/90' ≈ 95, -0.25/90' ≈ 25
    #    - save_percentage (25%): 55% ≈ 25, 70% ≈ 65, 82%+ ≈ 100
    #    - saves / 90' (15%): 1.5/90' ≈ 40, 3.5+/90' ≈ 95
    #    - clean sheets rate & goals conceded / 90' (15%)
    #    - box activity (high_claims + acted_as_sweeper / 90', 10%)
    #    - direct error malus: -8 pts per `errors_led_to_goal` (clamped >= 0)
    gk_parts: list[tuple[float, float]] = []

    if goals_prevented is not None and math.isfinite(goals_prevented):
        gp_p90 = goals_prevented / mins_90
        gp_score = _clamp(60.0 + gp_p90 * 140.0, 5.0, 100.0)
        gk_parts.append((gp_score, 0.35))

    if save_pct is not None and math.isfinite(save_pct):
        if save_pct <= 70.0:
            sp_score = _clamp(25.0 + ((save_pct - 55.0) / 15.0) * 40.0, 5.0, 65.0)
        else:
            sp_score = _clamp(65.0 + ((save_pct - 70.0) / 12.0) * 35.0, 65.0, 100.0)
        gk_parts.append((sp_score, 0.25))

    if saves is not None:
        saves_p90 = saves / mins_90
        saves_score = _clamp(40.0 + ((saves_p90 - 1.5) / 2.0) * 55.0, 10.0, 100.0)
        gk_parts.append((saves_score, 0.15))

    cs_gc_vals: list[float] = []
    if clean_sheets is not None:
        cs_rate = clean_sheets / mins_90
        cs_gc_vals.append(_clamp(20.0 + cs_rate * 160.0, 10.0, 100.0))
    if goals_conceded is not None:
        gc_p90 = goals_conceded / mins_90
        cs_gc_vals.append(_clamp(115.0 - gc_p90 * 40.0, 10.0, 100.0))
    if cs_gc_vals:
        gk_parts.append((sum(cs_gc_vals) / len(cs_gc_vals), 0.15))

    if high_claims is not None or acted_as_sweeper is not None:
        box_act_p90 = ((high_claims or 0) + (acted_as_sweeper or 0)) / mins_90
        box_score = _clamp(30.0 + box_act_p90 * 32.0, 20.0, 100.0)
        gk_parts.append((box_score, 0.10))

    goalkeeping_score: int | None = None
    if gk_parts:
        w_sum = sum(w for _, w in gk_parts)
        gk_weighted = sum(s * w for s, w in gk_parts) / w_sum
        gk_damped = 50.0 + (gk_weighted - 50.0) * sample_damp
        if errors_led_to_goal is not None and errors_led_to_goal > 0:
            gk_damped = max(0.0, gk_damped - 8.0 * float(errors_led_to_goal))
        goalkeeping_score = _clamp_int(gk_damped, 0, 100)

    # 2. `distribution` (base weight 20%):
    #    - pass_accuracy_pct (35%) + successful_passes / 90' (20%)
    #    - long_ball_accuracy_pct (25%) + accurate_long_balls / 90' (15%)
    #    - expected_assists xA (5%, small positive boost when xA > 0)
    succ_passes = (
        dist.successful_passes
        if (dist and dist.successful_passes is not None)
        else details.passing.successful_passes
    )
    pass_acc = (
        dist.pass_accuracy_pct
        if (dist and dist.pass_accuracy_pct is not None)
        else details.passing.successful_passes_pct
    )
    acc_long = (
        dist.accurate_long_balls
        if (dist and dist.accurate_long_balls is not None)
        else details.passing.accurate_long_balls
    )
    long_acc = (
        dist.long_ball_accuracy_pct
        if (dist and dist.long_ball_accuracy_pct is not None)
        else details.passing.accurate_long_balls_pct
    )
    dist_xa = (
        dist.expected_assists
        if (dist and dist.expected_assists is not None)
        else details.passing.xa
    )

    dist_parts: list[tuple[float, float]] = []
    if pass_acc is not None and math.isfinite(pass_acc):
        dist_parts.append((_clamp(25.0 + ((pass_acc - 55.0) / 35.0) * 75.0, 5.0, 100.0), 0.35))
    if succ_passes is not None:
        p90 = succ_passes / mins_90
        dist_parts.append((_clamp(35.0 + ((p90 - 14.0) / 24.0) * 63.0, 10.0, 100.0), 0.20))
    if long_acc is not None and math.isfinite(long_acc):
        dist_parts.append((_clamp(25.0 + ((long_acc - 25.0) / 43.0) * 75.0, 5.0, 100.0), 0.25))
    if acc_long is not None:
        lb_p90 = acc_long / mins_90
        dist_parts.append((_clamp(30.0 + ((lb_p90 - 2.0) / 7.0) * 70.0, 10.0, 100.0), 0.15))
    if dist_xa is not None and math.isfinite(dist_xa):
        dist_parts.append((_clamp(55.0 + dist_xa * 300.0, 55.0, 100.0), 0.05))

    distribution_score: int | None = None
    if dist_parts:
        w_sum = sum(w for _, w in dist_parts)
        dist_weighted = sum(s * w for s, w in dist_parts) / w_sum
        dist_damped = 50.0 + (dist_weighted - 50.0) * sample_damp
        distribution_score = _clamp_int(dist_damped, 0, 100)

    # 3. `discipline` (base weight 10%): starts at 100, -15/yellow, -40/red, clamped [0, 100]
    discipline_score: int | None = None
    if disc.yellow_cards is not None or disc.red_cards is not None:
        yc = disc.yellow_cards or 0
        rc = disc.red_cards or 0
        discipline_score = _clamp_int(100.0 - 15.0 * yc - 40.0 * rc, 0, 100)

    return CategoryScores(
        shooting=None,
        passing=None,
        possession=None,
        defending=None,
        discipline=discipline_score,
        goalkeeping=goalkeeping_score,
        distribution=distribution_score,
    )


def compute_gk_luck_status(goals_prevented: float | None) -> LuckStatus:
    """For goalkeepers, derive performance trend from live `goals_prevented` instead of Goals vs. xG."""
    if goals_prevented is None or not math.isfinite(goals_prevented):
        return "FAIR"
    if goals_prevented >= 1.5:
        return "OVERPERFORMING"
    if goals_prevented <= -1.5:
        return "UNDERPERFORMING"
    return "FAIR"


def compute_weighted_category_index(
    category_scores: CategoryScores,
    position: Position,
) -> tuple[int, CategoryWeights]:
    """
    Position-dependent weighted combination across the 5 active categories (`shooting`, `passing`,
    `possession`, `defending`, `discipline`).
    - Categories with `None` score or `0.0` position weight are excluded (never treated as 0).
    - Remaining active weights are proportionally rescaled to sum to exactly 100 %.
    - Returns `(index_score, category_weights)` where `category_weights` holds integer percentages
      summing to 100 (or all 0 if no scored categories are available).
    """
    weighted_float, weights = _compute_weighted_category_index_exact(category_scores, position)
    return _clamp_int(weighted_float, 0, 100), weights


def compute_upside_bonus(
    category_scores: CategoryScores,
    position: Position,
    goals: int = 0,
    xg: float = 0.0,
    assists: int = 0,
    xa: float = 0.0,
    minutes_played_season: int = 0,
    penalties_saved: int | None = None,
    goals_prevented: float | None = None,
) -> tuple[float, int, str | None]:
    """
    Asymmetric, strictly non-negative (`>= 0`) upside / scorer bonus added on top of the
    position-weighted base index. Classic specialists receive 0 (never a penalty).

    For `GK` (max +10 pts, strictly >= 0):
      - Penalty bonus: `penalties_saved >= 1` -> `+3` per saved penalty (max `+6`, 0 faced/saved = `0`)
      - Distribution bonus: `distribution > 75` -> up to `+4` (`((distribution - 75) / 25) * 4`)
      - Shot-stopping bonus: `goals_prevented >= 2.0` -> up to `+3` (damped below 270 min)

    Returns `(upside_exact_float, upside_bonus_int, upside_bonus_label)`.
    """
    if minutes_played_season <= 0:
        return 0.0, 0, None

    mins_90 = max(1.0, minutes_played_season / 90.0)
    sample_damp = 1.0 if minutes_played_season >= 270 else _clamp(minutes_played_season / 270.0, 0.0, 1.0)
    raw_scorer_per_90 = ((goals * 0.55 + xg * 0.45) + (assists * 0.55 + xa * 0.45)) / mins_90
    scorer_per_90 = raw_scorer_per_90 * sample_damp

    sh = category_scores.shooting
    pa = category_scores.passing
    df = category_scores.defending

    upside_exact = 0.0
    label: str | None = None

    if position == "DEF":
        total = 0.0
        if sh is not None and sh > 60:
            total += min(6.0, ((sh - 60.0) / 40.0) * 6.0)
        if scorer_per_90 > 0.15:
            total += min(6.0, (scorer_per_90 - 0.15) * 18.0)
        if pa is not None and pa > 78:
            total += min(3.0, ((pa - 78.0) / 22.0) * 3.0)
        upside_exact = min(12.0, max(0.0, total))
        label = "Offensiv-Bonus"
    elif position == "MID":
        off_part = 0.0
        def_part = 0.0
        if sh is not None and sh > 68:
            off_part += min(5.0, ((sh - 68.0) / 32.0) * 5.0)
        if scorer_per_90 > 0.35:
            off_part += min(4.0, (scorer_per_90 - 0.35) * 10.0)
        if df is not None and df > 75:
            def_part += min(4.0, ((df - 75.0) / 25.0) * 4.0)
        upside_exact = min(8.0, max(0.0, off_part + def_part))
        label = "Rohpunkte-Bonus" if def_part > off_part else "Scorer-Bonus"
    elif position == "FWD":
        pass_part = 0.0
        def_part = 0.0
        if pa is not None and pa > 70:
            pass_part += min(4.0, ((pa - 70.0) / 30.0) * 4.0)
        if df is not None and df > 65:
            def_part += min(3.0, ((df - 65.0) / 35.0) * 3.0)
        upside_exact = min(6.0, max(0.0, pass_part + def_part))
        label = "Rohpunkte-Bonus" if def_part > pass_part else "Vorbereiter-Bonus"
    elif position == "GK":
        pen_part = min(6.0, float(penalties_saved) * 3.0) if (penalties_saved is not None and penalties_saved >= 1) else 0.0
        dist_val = category_scores.distribution if category_scores.distribution is not None else pa
        dist_part = min(4.0, ((dist_val - 75.0) / 25.0) * 4.0) if (dist_val is not None and dist_val > 75) else 0.0
        shot_part = (
            min(3.0, (1.0 + (goals_prevented - 2.0) * 0.8) * sample_damp)
            if (goals_prevented is not None and math.isfinite(goals_prevented) and goals_prevented >= 2.0)
            else 0.0
        )
        upside_exact = min(10.0, max(0.0, pen_part + dist_part + shot_part))
        if pen_part > 0.0 and pen_part >= shot_part and pen_part >= dist_part:
            label = "Elfmeter-Killer"
        elif shot_part > 0.0 and shot_part >= dist_part:
            label = "Shot-Stopper-Bonus"
        elif dist_part > 0.0:
            label = "Spieleröffnungs-Bonus"

    upside_int = int(round(upside_exact))
    final_label = label if upside_int >= 2 else None
    return upside_exact, upside_int, final_label


def combine_category_scores(
    category_scores: CategoryScores,
    position: Position,
) -> int:
    """Return position-weighted 5-category `index_score` (0..100)."""
    index_score, _ = compute_weighted_category_index(category_scores, position)
    return index_score


def compute_luck_status(
    goals_actual: int,
    assists_actual: int,
    xg: float,
    xa: float,
    has_expected_stats: bool = True,
) -> LuckStatus:
    """Section 4.C Luck-Check: diff = (goals + assists) - (xg + xa)."""
    if not has_expected_stats:
        return "FAIR"
    diff = (goals_actual + assists_actual) - (xg + xa)
    if diff > 2.0:
        return "OVERPERFORMING"
    if diff < -2.0:
        return "UNDERPERFORMING"
    return "FAIR"


def compute_verdict(buy_score: int) -> Verdict:
    """Section 4.E Verdict thresholds."""
    if buy_score >= VERDICT_THRESHOLDS["buy"]:
        return "BUY"
    if buy_score >= VERDICT_THRESHOLDS["watch"]:
        return "WATCH"
    return "AVOID"


_DISPLAY_SURNAME_PARTICLES = {
    "van",
    "von",
    "de",
    "del",
    "della",
    "der",
    "den",
    "da",
    "di",
    "do",
    "dos",
    "el",
    "al",
    "st",
    "st.",
    "le",
    "la",
}


def extract_display_surname(full_name: str) -> str:
    """Extract clean display surname preserving capitalization, accents & surname particles (e.g. 'de Ligt')."""
    tokens = [t for t in full_name.strip().split() if t]
    if not tokens:
        return ""
    if len(tokens) == 1:
        return tokens[0]
    rest = tokens[1:]
    idx = len(rest) - 1
    while idx > 0 and rest[idx - 1].lower() in _DISPLAY_SURNAME_PARTICLES:
        idx -= 1
    return " ".join(rest[idx:])


def compute_player_availability(
    starts_season: int,
    team_matches_season: int,
    minutes_played_season: int,
) -> PlayerAvailability:
    """Compute season startelf & minutes availability rates rounded to 1 decimal place."""
    team_matches = max(1, int(team_matches_season))
    starts = max(0, min(int(starts_season), team_matches))
    minutes = max(0, int(minutes_played_season))
    start_rate = round(min(100.0, (starts / max(1, team_matches)) * 100.0), 1)
    minutes_rate = round(min(100.0, (minutes / max(1, team_matches * 90)) * 100.0), 1)
    return PlayerAvailability(
        starts_season=starts,
        team_matches_season=team_matches,
        minutes_played_season=minutes,
        start_rate_pct=start_rate,
        minutes_rate_pct=minutes_rate,
    )


def compute_competition_status(
    player: RawPlayerStats,
    squad_players: list[RawPlayerStats],
    unavailable_team_players: list[TeamUnavailablePlayer] | None = None,
    injured_competitor_names: list[str] | None = None,
    team_matches_season: int = 10,
) -> CompetitionStatus:
    """
    Compute positional squad competition status (`COMPETITOR_INJURED`, `LOW_COMPETITION`,
    `NORMAL`, `HIGH_COMPETITION`) for a player within his own club & position.
    """
    self_norm_g = normalize_name(player.name)
    self_norm_s = normalize_ascii_simple(player.name)
    min_minutes_threshold = 45 if team_matches_season <= 3 else 90
    min_games_threshold = 1 if team_matches_season <= 2 else 3

    # Relevant competitors = other squad players at the same club & position with meaningful appearances
    seen_comp_keys: set[str] = set()
    for other in squad_players:
        if other.team_short != player.team_short or other.position != player.position:
            continue
        o_g = normalize_name(other.name)
        o_s = normalize_ascii_simple(other.name)
        if o_g == self_norm_g or o_s == self_norm_s:
            continue
        if other.minutes >= min_minutes_threshold or other.games >= min_games_threshold:
            seen_comp_keys.add(o_g or o_s)

    total_competitors = len(seen_comp_keys)

    # Unavailable positional competitors (injured or suspended teammates at the same position, excluding self)
    unavail_surnames: list[str] = []
    seen_unavail_keys: set[str] = set()

    if unavailable_team_players:
        for u in unavailable_team_players:
            if u.position != player.position:
                continue
            u_g = normalize_name(u.name)
            u_s = normalize_ascii_simple(u.name)
            if u_g == self_norm_g or u_s == self_norm_s or u_g in seen_unavail_keys:
                continue
            seen_unavail_keys.add(u_g)
            surname = extract_display_surname(u.name)
            if surname:
                unavail_surnames.append(surname)

    if injured_competitor_names:
        for raw_name in injured_competitor_names:
            u_g = normalize_name(raw_name)
            u_s = normalize_ascii_simple(raw_name)
            if not u_g or u_g == self_norm_g or u_s == self_norm_s or u_g in seen_unavail_keys:
                continue
            seen_unavail_keys.add(u_g)
            surname = extract_display_surname(raw_name)
            if surname:
                unavail_surnames.append(surname)

    unavail_surnames.sort(key=lambda s: normalize_ascii_simple(s))
    injured_count = len(unavail_surnames)

    if injured_count >= 1:
        level: CompetitionLevel = "COMPETITOR_INJURED"
    elif total_competitors <= 1:
        level = "LOW_COMPETITION"
    elif total_competitors >= 4:
        level = "HIGH_COMPETITION"
    else:
        level = "NORMAL"

    return CompetitionStatus(
        level=level,
        total_competitors=total_competitors,
        injured_count=injured_count,
        injured_names=unavail_surnames,
    )


class ScoringEngine:
    """Computes complete `PlayerRecord` entries dynamically from live Bundesliga data."""

    def score_players(
        self,
        raw_players: list[RawPlayerStats],
        schedule: ScheduleBundle,
        context: ContextBundle,
        press_by_key: dict[str, list[PressItem]],
        now_utc: datetime | None = None,
        teams: dict[str, TeamInfo] | None = None,
    ) -> list[PlayerRecord]:
        ref_date = (now_utc or datetime.now(timezone.utc)).date()

        # Precompute position-relative metric & category-composite distributions across all live players
        cohort_distributions = self._build_cohort_distributions(raw_players)
        category_composites = self._build_category_composite_distributions(
            raw_players, cohort_distributions
        )
        squad_by_team: dict[str, list[RawPlayerStats]] = {}
        for p in raw_players:
            squad_by_team.setdefault(p.team_short, []).append(p)

        scored: list[PlayerRecord] = []
        for raw in raw_players:
            record = self.score_single_player(
                raw=raw,
                schedule=schedule,
                context=context,
                press_items=press_by_key.get(player_match_key(raw.name, raw.team_short), []),
                ref_date=ref_date,
                cohort_distributions=cohort_distributions,
                category_composites=category_composites,
                teams=teams,
                club_squad=squad_by_team.get(raw.team_short, []),
            )
            scored.append(record)

        scored.sort(
            key=lambda p: (
                -p.recommendation.buy_score,
                -p.performance.index_score,
                -p.recommendation.startelf_probability,
                p.name,
            )
        )
        return scored

    def _compute_raw_category_composite(
        self,
        raw: RawPlayerStats,
        cat_name: str,
        pos_dists: dict[str, list[list[float]]],
    ) -> float | None:
        """Compute weighted average of individual metric scores for one category (None if no live data)."""
        specs = _metric_specs_by_category(raw.position)[cat_name]
        metric_pops = pos_dists.get(cat_name, [])
        mins_90 = max(raw.minutes, 90) / 90.0

        weighted_sum = 0.0
        total_weight = 0.0
        for idx, (extractor, weight, higher_is_better, ref_high) in enumerate(specs):
            val = extractor(raw, mins_90)
            if val is None or not math.isfinite(val):
                continue
            pop = metric_pops[idx] if idx < len(metric_pops) else []
            m_score = _percentile_z_score(val, pop, higher_is_better, ref_high)
            weighted_sum += m_score * weight
            total_weight += weight

        if total_weight <= 0.0:
            return None
        return weighted_sum / total_weight

    def _build_category_composite_distributions(
        self,
        raw_players: list[RawPlayerStats],
        cohort_distributions: dict[Position, dict[str, list[list[float]]]],
    ) -> dict[Position, dict[str, list[float]]]:
        """
        Build cohort-wide distributions of each category's composite score so that the final
        category score is a true position-relative 0..100 percentile/Z-score without variance compression.
        """
        result: dict[Position, dict[str, list[float]]] = {}
        for pos in ("GK", "DEF", "MID", "FWD"):
            pos_players = [p for p in raw_players if p.position == pos and p.minutes > 0]
            bench_180 = [p for p in pos_players if p.minutes >= 180]
            bench_90 = [p for p in pos_players if p.minutes >= 90]
            cohort = bench_180 if len(bench_180) >= 3 else (bench_90 if len(bench_90) >= 3 else pos_players)
            pos_dists = cohort_distributions.get(pos, {})  # type: ignore[arg-type]

            cat_map: dict[str, list[float]] = {}
            for cat_name in CATEGORY_NAMES:
                vals: list[float] = []
                for p in cohort:
                    comp = self._compute_raw_category_composite(p, cat_name, pos_dists)
                    if comp is not None and math.isfinite(comp):
                        vals.append(comp)
                cat_map[cat_name] = vals
            result[pos] = cat_map  # type: ignore[index]
        return result

    def _build_cohort_distributions(
        self,
        raw_players: list[RawPlayerStats],
    ) -> dict[Position, dict[str, list[list[float]]]]:
        """
        For each position (`GK`, `DEF`, `MID`, `FWD`) and each of the 5 categories,
        collect live per-90 / rate value lists across active players of that position.
        """
        distributions: dict[Position, dict[str, list[list[float]]]] = {}

        for pos in ("GK", "DEF", "MID", "FWD"):
            pos_players = [p for p in raw_players if p.position == pos and p.minutes > 0]
            # Prefer players with >= 180 minutes (or >= 90) so short cameos never skew cohort stats
            bench_180 = [p for p in pos_players if p.minutes >= 180]
            bench_90 = [p for p in pos_players if p.minutes >= 90]
            if len(bench_180) >= 3:
                cohort = bench_180
            elif len(bench_90) >= 3:
                cohort = bench_90
            else:
                cohort = pos_players

            specs_by_cat = _metric_specs_by_category(pos)  # type: ignore[arg-type]
            cat_dists: dict[str, list[list[float]]] = {}

            for cat_name, specs in specs_by_cat.items():
                metric_lists: list[list[float]] = []
                for extractor, _, _, _ in specs:
                    vals: list[float] = []
                    for p in cohort:
                        mins_90 = max(p.minutes, 90) / 90.0
                        v = extractor(p, mins_90)
                        if v is not None and math.isfinite(v):
                            vals.append(v)
                    metric_lists.append(vals)
                cat_dists[cat_name] = metric_lists

            distributions[pos] = cat_dists  # type: ignore[index]

        return distributions

    def _find_own_absence(
        self,
        raw: RawPlayerStats,
        context: ContextBundle,
        teams: dict[str, TeamInfo] | None,
    ) -> TeamUnavailablePlayer | None:
        """Check whether the player is listed as SUSPENDED or INJURED in `teams[player.team].unavailable_players`."""
        norm_g = normalize_name(raw.name)
        norm_s = normalize_ascii_simple(raw.name)

        if teams:
            team_info = teams.get(raw.team)
            if team_info is None:
                for info in teams.values():
                    if info.team_short == raw.team_short:
                        team_info = info
                        break
            if team_info is not None:
                for unav in team_info.unavailable_players:
                    if normalize_name(unav.name) == norm_g or normalize_ascii_simple(unav.name) == norm_s:
                        return unav

        # Fallback if `teams` wasn't passed (e.g. legacy callers/tests using ContextBundle directly)
        for entry in context.unavailable_by_team.get(raw.team_short, []):
            if normalize_name(entry.name) == norm_g or normalize_ascii_simple(entry.name) == norm_s:
                return TeamUnavailablePlayer(
                    name=entry.name,
                    position=entry.position,
                    type=entry.unavailable_type,
                    reason=entry.status,
                    expected_return=None if entry.expected_return.lower() == "unbekannt" else entry.expected_return,
                )

        p_key = player_match_key(raw.name, raw.team_short)
        if p_key in context.self_injured_keys:
            return TeamUnavailablePlayer(
                name=raw.name,
                position=raw.position,
                type="INJURED",
                reason="Verletzt",
                expected_return=None,
            )
        return None

    def score_single_player(
        self,
        raw: RawPlayerStats,
        schedule: ScheduleBundle,
        context: ContextBundle,
        press_items: list[PressItem],
        ref_date: date,
        cohort_distributions: dict[Position, dict[str, list[list[float]]]] | None = None,
        category_composites: dict[Position, dict[str, list[float]]] | None = None,
        teams: dict[str, TeamInfo] | None = None,
        club_squad: list[RawPlayerStats] | None = None,
    ) -> PlayerRecord:
        p_key = player_match_key(raw.name, raw.team_short)
        name_simple = normalize_ascii_simple(raw.name)
        standing = schedule.standings.get(raw.team_short)
        team_matches = max(
            standing.matches if standing and standing.matches > 0 else schedule.current_matchday,
            raw.games,
            raw.starts,
            1,
        )

        own_absence = self._find_own_absence(raw=raw, context=context, teams=teams)
        is_self_unavailable = own_absence is not None
        injured_competitors = context.injured_competitors_by_player_key.get(p_key, [])
        upcoming_bl = schedule.upcoming_bl_by_team.get(raw.team_short, [])[:4]
        rest_days = schedule.rest_days_by_team.get(raw.team_short, 7)
        next_bl_date_str = schedule.next_bl_date_by_team.get(raw.team_short)
        next_bl_date = date.fromisoformat(next_bl_date_str) if next_bl_date_str else None
        next_bl_matchday = (
            upcoming_bl[0].matchday
            if upcoming_bl
            else min(34, schedule.current_matchday + 1)
        )

        # A0. Season availability (starts, team matches, minutes, start_rate_pct, minutes_rate_pct)
        availability = compute_player_availability(
            starts_season=raw.starts,
            team_matches_season=team_matches,
            minutes_played_season=raw.minutes,
        )

        # A1. Structured injury, suspension & fitness prognosis (`health`)
        last_played_dates = [
            date.fromisoformat(app.date)
            for app in raw.recent_appearances
            if app.minutes_played > 0 and len(app.date) == 10
        ]
        last_played_date = max(last_played_dates) if last_played_dates else None
        health = compute_player_health(
            own_absence=own_absence,
            ref_date=ref_date,
            next_bl_date=next_bl_date,
            next_bl_matchday=next_bl_matchday,
            recent_press=press_items,
            last_played_date=last_played_date,
        )

        # A. Workload, rotation & Schonungs-Bonus
        workload, recent_bl_starts, recent_bl_count = self._compute_workload(
            raw=raw,
            schedule=schedule,
            rest_days=rest_days,
            next_bl_date=next_bl_date,
            is_self_injured=is_self_unavailable,
            ref_date=ref_date,
        )

        # B. Startelf probability (0-98; strictly 0 if SUSPENDED or INJURED; Predicted-XI adjustment for fit players)
        recent_warning_press = self._has_recent_sentiment(press_items, "WARNING", ref_date, days=5)
        recent_positive_press = self._has_recent_sentiment(press_items, "POSITIVE", ref_date, days=5)
        startelf_prob = self._compute_startelf_probability(
            raw=raw,
            team_matches=team_matches,
            recent_bl_starts=recent_bl_starts,
            recent_bl_count=recent_bl_count,
            workload=workload,
            has_warning_press=recent_warning_press,
            has_injured_competitor=len(injured_competitors) > 0,
            own_absence=own_absence,
            predicted_xi_status=raw.predicted_xi_status,
        )

        # C. Dynamic 5-category Position-Weighted Performance-Index (no Kickbase point estimates!)
        is_set_piece = name_simple in context.overrides.set_piece_takers
        performance = self._compute_performance(
            raw=raw,
            is_set_piece_override=is_set_piece,
            cohort_distributions=cohort_distributions,
            category_composites=category_composites,
        )

        # Context: yellow cards, suspension risk & structured positional competition status
        yellow_cards = (
            raw.performance_details.discipline.yellow_cards
            if raw.performance_details.discipline.yellow_cards is not None
            else raw.yellow_cards
        )
        suspension_risk = yellow_cards in (4, 9, 14)

        team_unavail_list: list[TeamUnavailablePlayer] = []
        if teams:
            t_info = teams.get(raw.team)
            if t_info is None:
                for info in teams.values():
                    if info.team_short == raw.team_short:
                        t_info = info
                        break
            if t_info is not None:
                team_unavail_list = t_info.unavailable_players

        competition_status = compute_competition_status(
            player=raw,
            squad_players=club_squad if club_squad is not None else [raw],
            unavailable_team_players=team_unavail_list,
            injured_competitor_names=[c.name for c in injured_competitors],
            team_matches_season=team_matches,
        )

        player_context = PlayerContext(
            yellow_cards=yellow_cards,
            suspension_risk=suspension_risk,
            injured_competitors=injured_competitors,
            upcoming_bundesliga=upcoming_bl,
            competition_status=competition_status,
        )

        # E. Weighted Buy-Score & Verdict (index_score = 30% factor; own absence enforces AVOID + cap)
        buy_score = self._compute_buy_score(
            startelf_prob=startelf_prob,
            workload=workload,
            performance=performance,
            upcoming_bl=upcoming_bl,
            press_items=press_items,
            suspension_risk=suspension_risk,
            has_injured_competitor=len(injured_competitors) > 0,
            own_absence=own_absence,
            ref_date=ref_date,
        )
        verdict: Verdict = "AVOID" if own_absence is not None else compute_verdict(buy_score)
        summary_reason = self._build_summary_reason(
            verdict=verdict,
            startelf_prob=startelf_prob,
            workload=workload,
            performance=performance,
            upcoming_bl=upcoming_bl,
            has_warning_press=recent_warning_press,
            has_positive_press=recent_positive_press,
            suspension_risk=suspension_risk,
            has_injured_competitor=len(injured_competitors) > 0,
            own_absence=own_absence,
            predicted_xi_status=raw.predicted_xi_status,
            position=raw.position,
        )

        # F. Multi-stage Kickbase Matchday Points Prediction for upcoming BL match
        prediction = predict_matchday_points(
            raw=raw,
            performance=performance,
            health=health,
            workload=workload,
            startelf_probability=startelf_prob,
            upcoming_bl=upcoming_bl,
            teams=teams,
            team_matches_season=team_matches,
            next_bl_date=next_bl_date,
            ref_date=ref_date,
        )

        kickbase_id = context.overrides.kickbase_ids.get(name_simple, "")

        return PlayerRecord(
            kickbase_id=kickbase_id,
            name=raw.name,
            short_name=make_short_name(raw.name),
            team=raw.team,
            team_short=raw.team_short,
            position=raw.position,
            recommendation=Recommendation(
                buy_score=buy_score,
                verdict=verdict,
                startelf_probability=startelf_prob,
                summary_reason=summary_reason,
            ),
            availability=availability,
            health=health,
            workload=workload,
            performance=performance,
            prediction=prediction,
            press=press_items[:3],
            context=player_context,
        )

    # ------------------------------------------------------------------
    # Section 4.A: Workload, Rotation & Schonungs-Bonus
    # ------------------------------------------------------------------

    def _compute_workload(
        self,
        raw: RawPlayerStats,
        schedule: ScheduleBundle,
        rest_days: int,
        next_bl_date: date | None,
        is_self_injured: bool,
        ref_date: date,
    ) -> tuple[Workload, int, int]:
        cutoff_7 = ref_date - timedelta(days=7)
        cutoff_14 = ref_date - timedelta(days=14)
        cutoff_5 = ref_date - timedelta(days=5)

        merged_by_key: dict[tuple[str, str], RecentMatch] = {}

        for app in raw.recent_appearances:
            key = (app.date, app.competition)
            merged_by_key[key] = RecentMatch(
                date=app.date,
                competition=app.competition,
                opponent=app.opponent,
                minutes_played=max(0, min(135, app.minutes_played)),
                started=app.started,
            )

        team_recent_fixtures = schedule.recent_matches_by_team.get(raw.team_short, [])
        has_exact_boxscores = len(raw.recent_appearances) > 0

        for fx in team_recent_fixtures:
            key = (fx.date, fx.competition)
            if key not in merged_by_key:
                if has_exact_boxscores:
                    merged_by_key[key] = RecentMatch(
                        date=fx.date,
                        competition=fx.competition,
                        opponent=fx.opponent,
                        minutes_played=0,
                        started=False,
                    )
                else:
                    avg_min = (raw.minutes / raw.games) if raw.games > 0 else 0.0
                    est_min = 0 if is_self_injured else int(round(_clamp(avg_min, 0.0, 90.0)))
                    merged_by_key[key] = RecentMatch(
                        date=fx.date,
                        competition=fx.competition,
                        opponent=fx.opponent,
                        minutes_played=est_min,
                        started=est_min >= 55,
                    )

        all_recent = sorted(merged_by_key.values(), key=lambda m: m.date, reverse=True)

        bl_history = [m for m in all_recent if m.competition == "Bundesliga"][:5]
        recent_bl_count = len(bl_history)
        recent_bl_starts = sum(1 for m in bl_history if m.started)

        last_14_matches = [m for m in all_recent if date.fromisoformat(m.date) >= cutoff_14]
        minutes_7 = sum(
            m.minutes_played for m in last_14_matches if date.fromisoformat(m.date) >= cutoff_7
        )
        minutes_14 = sum(m.minutes_played for m in last_14_matches)

        non_bl_last_5 = [
            m
            for m in last_14_matches
            if m.competition != "Bundesliga" and date.fromisoformat(m.date) >= cutoff_5
        ]
        recent_non_bl_heavy = any(m.minutes_played >= 75 for m in non_bl_last_5) and rest_days <= 4

        upcoming_other = schedule.upcoming_other_by_team.get(raw.team_short, [])

        has_non_bl_near_next_bl = False
        if next_bl_date is not None:
            for m in last_14_matches:
                if m.competition != "Bundesliga":
                    if abs((next_bl_date - date.fromisoformat(m.date)).days) <= 4:
                        has_non_bl_near_next_bl = True
            for u in upcoming_other:
                if abs((date.fromisoformat(u.date) - next_bl_date).days) <= 4:
                    has_non_bl_near_next_bl = True

        if (minutes_7 >= 155 and rest_days <= 3) or recent_non_bl_heavy:
            risk_level: RiskLevel = "HIGH"
        elif minutes_7 >= 90 and has_non_bl_near_next_bl:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        avg_bl_minutes = (raw.minutes / raw.games) if raw.games > 0 else 0.0
        is_regular_starter = raw.games >= 3 and avg_bl_minutes >= 60.0
        rest_bonus = (
            not is_self_injured
            and is_regular_starter
            and len(non_bl_last_5) > 0
            and any(m.minutes_played <= 25 for m in non_bl_last_5)
        )

        workload = Workload(
            risk_level=risk_level,
            rest_bonus=rest_bonus,
            minutes_last_7_days=minutes_7,
            minutes_last_14_days=minutes_14,
            rest_days_until_next_bl=rest_days,
            recent_matches=last_14_matches[:5],
            upcoming_other_competitions=upcoming_other[:3],
        )
        return workload, recent_bl_starts, recent_bl_count

    # ------------------------------------------------------------------
    # Section 4.B: Startelf Probability
    # ------------------------------------------------------------------

    def _compute_startelf_probability(
        self,
        raw: RawPlayerStats,
        team_matches: int,
        recent_bl_starts: int,
        recent_bl_count: int,
        workload: Workload,
        has_warning_press: bool,
        has_injured_competitor: bool,
        own_absence: TeamUnavailablePlayer | None,
        predicted_xi_status: PredictedXiStatus = "UNKNOWN",
    ) -> int:
        # Highest priority: own absence (SUSPENDED or INJURED) -> 0 %
        if own_absence is not None:
            return 0

        season_start_ratio = _clamp(raw.starts / max(team_matches, 1), 0.0, 1.0)
        season_base = 5.0 + season_start_ratio * 85.0

        if recent_bl_count >= 2:
            recent_ratio = recent_bl_starts / recent_bl_count
            recent_base = 8.0 + recent_ratio * 82.0
            weight_recent = 0.78 if recent_bl_count >= 4 else 0.62
            prob = weight_recent * recent_base + (1.0 - weight_recent) * season_base
        else:
            prob = season_base

        if raw.games == 0 and recent_bl_starts == 0:
            prob = 5.0

        if workload.rest_bonus:
            prob += 8.0
        if workload.risk_level == "HIGH":
            prob -= 15.0
        elif workload.risk_level == "MEDIUM":
            prob -= 5.0
        if has_warning_press:
            prob -= 25.0
        if has_injured_competitor:
            prob += 8.0

        # FotMob Predicted-XI signal for fit players
        if predicted_xi_status == "STARTER":
            prob = min(98.0, prob + 12.0)
        elif predicted_xi_status == "BENCH":
            prob = max(5.0, prob - 15.0)

        return _clamp_int(prob, 0, 98)

    # ------------------------------------------------------------------
    # Section 5: Dynamic 5-Category Performance-Index (Live FotMob / Fallback)
    # ------------------------------------------------------------------

    def _compute_performance(
        self,
        raw: RawPlayerStats,
        is_set_piece_override: bool,
        cohort_distributions: dict[Position, dict[str, list[list[float]]]] | None,
        category_composites: dict[Position, dict[str, list[float]]] | None = None,
    ) -> Performance:
        details = raw.performance_details
        minutes = max(0, raw.minutes)
        matches = max(0, raw.games)

        goals_actual = details.shooting.goals if details.shooting.goals is not None else raw.goals
        assists_actual = details.passing.assists if details.passing.assists is not None else raw.assists
        xg_val = details.shooting.xg if details.shooting.xg is not None else raw.xg
        xa_val = details.passing.xa if details.passing.xa is not None else raw.xa
        has_expected = details.shooting.xg is not None or details.passing.xa is not None

        if minutes <= 0 or matches <= 0:
            zero_weights = (
                CategoryWeights(goalkeeping=0, distribution=0, discipline=0)
                if raw.position == "GK"
                else CategoryWeights()
            )
            return Performance(
                index_score=0,
                upside_bonus=0,
                upside_bonus_label=None,
                data_source=raw.performance_source,
                minutes_played_season=0,
                matches_played_season=0,
                luck_status="FAIR",
                goals_actual=0,
                xg=0.0,
                assists_actual=0,
                xa=0.0,
                set_piece_taker=is_set_piece_override,
                category_scores=CategoryScores(),
                category_weights=zero_weights,
                details=details,
            )

        # Dedicated 3-category Goalkeeper performance rating (`goalkeeping` 70%, `distribution` 20%, `discipline` 10%)
        if raw.position == "GK":
            gk_det = details.goalkeeping
            dist_det = details.distribution
            gk_xa = (
                dist_det.expected_assists
                if (dist_det is not None and dist_det.expected_assists is not None)
                else xa_val
            )
            gk_gp = (
                gk_det.goals_prevented
                if (gk_det is not None and gk_det.goals_prevented is not None)
                else raw.goals_prevented
            )
            gk_pens_saved = gk_det.penalties_saved if gk_det is not None else None

            category_scores = compute_gk_category_scores(raw)
            base_index_float, category_weights = _compute_weighted_category_index_exact(category_scores, "GK")
            upside_exact, upside_bonus, upside_bonus_label = compute_upside_bonus(
                category_scores=category_scores,
                position="GK",
                minutes_played_season=minutes,
                penalties_saved=gk_pens_saved,
                goals_prevented=gk_gp,
            )
            index_score = min(100, _clamp_int(base_index_float + upside_exact, 0, 100))
            luck_status = compute_gk_luck_status(gk_gp)

            return Performance(
                index_score=index_score,
                upside_bonus=upside_bonus,
                upside_bonus_label=upside_bonus_label,
                data_source=raw.performance_source,
                minutes_played_season=minutes,
                matches_played_season=matches,
                luck_status=luck_status,
                goals_actual=goals_actual,
                xg=round(max(0.0, xg_val), 2),
                assists_actual=assists_actual,
                xa=round(max(0.0, gk_xa), 2),
                set_piece_taker=is_set_piece_override,
                category_scores=category_scores,
                category_weights=category_weights,
                details=details,
            )

        mins_90 = max(minutes, 90) / 90.0
        # Slight damping for low-minute samples (< 180 season minutes)
        sample_damp = 1.0 if minutes >= 180 else _clamp(0.45 + 0.55 * (minutes / 180.0), 0.45, 1.0)

        pos_dists = (cohort_distributions or {}).get(raw.position, {})
        pos_comp_dists = (category_composites or {}).get(raw.position, {})

        cat_results: dict[str, int | None] = {}
        for cat_name in CATEGORY_NAMES:
            raw_cat_score = self._compute_raw_category_composite(raw, cat_name, pos_dists)
            if raw_cat_score is None:
                cat_results[cat_name] = None
                continue

            # Re-rank category composite across position cohort (eliminates multi-metric variance compression)
            comp_pop = pos_comp_dists.get(cat_name, [])
            if len(comp_pop) >= 3:
                scaled_cat = _percentile_z_score(raw_cat_score, comp_pop, True, 85.0)
            else:
                scaled_cat = raw_cat_score

            # Dampen small-sample (< 180 min) scores smoothly toward baseline 40
            damped = 40.0 + (scaled_cat - 40.0) * sample_damp
            if minutes < 180:
                damped *= 0.80 + 0.20 * (minutes / 180.0)
            cat_results[cat_name] = _clamp_int(damped, 0, 100)

        category_scores = CategoryScores(**cat_results)
        base_index_float, category_weights = _compute_weighted_category_index_exact(category_scores, raw.position)
        upside_exact, upside_bonus, upside_bonus_label = compute_upside_bonus(
            category_scores=category_scores,
            position=raw.position,
            goals=goals_actual,
            xg=xg_val,
            assists=assists_actual,
            xa=xa_val,
            minutes_played_season=minutes,
        )
        index_score = min(100, _clamp_int(base_index_float + upside_exact, 0, 100))

        # Infer set-piece taker from overrides or live crossing/chance-creation rates
        chances_p90 = _p90(details.passing.chances_created, mins_90) or 0.0
        crosses_p90 = _p90(details.passing.successful_crosses, mins_90) or 0.0
        has_penalties = (
            details.shooting.xg is not None
            and details.shooting.non_penalty_xg is not None
            and (details.shooting.xg - details.shooting.non_penalty_xg) >= 0.7
        )
        set_piece_taker = (
            is_set_piece_override
            or has_penalties
            or (minutes >= 270 and (chances_p90 >= 2.2 or crosses_p90 >= 1.5))
        )

        luck_status = compute_luck_status(
            goals_actual=goals_actual,
            assists_actual=assists_actual,
            xg=xg_val,
            xa=xa_val,
            has_expected_stats=has_expected,
        )

        return Performance(
            index_score=index_score,
            upside_bonus=upside_bonus,
            upside_bonus_label=upside_bonus_label,
            data_source=raw.performance_source,
            minutes_played_season=minutes,
            matches_played_season=matches,
            luck_status=luck_status,
            goals_actual=goals_actual,
            xg=round(max(0.0, xg_val), 2),
            assists_actual=assists_actual,
            xa=round(max(0.0, xa_val), 2),
            set_piece_taker=set_piece_taker,
            category_scores=category_scores,
            category_weights=category_weights,
            details=details,
        )

    # ------------------------------------------------------------------
    # Section 4.E: Final Buy-Score & German Summary Reason
    # ------------------------------------------------------------------

    def _compute_buy_score(
        self,
        startelf_prob: int,
        workload: Workload,
        performance: Performance,
        upcoming_bl: list,
        press_items: list[PressItem],
        suspension_risk: bool,
        has_injured_competitor: bool,
        own_absence: TeamUnavailablePlayer | None,
        ref_date: date,
    ) -> int:
        # 1. Startelf & Belastung (35%)
        workload_adj = 4.0 if workload.rest_bonus else 0.0
        if workload.risk_level == "HIGH":
            workload_adj -= 12.0
        elif workload.risk_level == "MEDIUM":
            workload_adj -= 4.0
        startelf_component = _clamp(startelf_prob + workload_adj, 0.0, 100.0)

        # 2. Performance-Index (30%) + Breakout-Bonus bei UNDERPERFORMING
        perf_adj = 0.0
        if performance.luck_status == "UNDERPERFORMING":
            perf_adj = 5.0
        elif performance.luck_status == "OVERPERFORMING":
            perf_adj = -3.0
        perf_component = _clamp(performance.index_score + perf_adj, 0.0, 100.0)

        # 3. Spielplan-Score der nächsten 3-4 BL-Spiele (20%)
        if upcoming_bl:
            avg_diff = sum(fx.difficulty for fx in upcoming_bl[:4]) / len(upcoming_bl[:4])
            schedule_component = _clamp(116.5 - avg_diff * 20.5, 10.0, 98.0)
        else:
            schedule_component = 55.0

        # 4. Trainer-Radar / Presse-Sentiment der letzten 5 Tage (10%)
        recent_press = [
            item
            for item in press_items
            if (ref_date - date.fromisoformat(item.date)).days <= 5
        ]
        press_component = 55.0
        if recent_press:
            pos_cnt = sum(1 for i in recent_press if i.sentiment == "POSITIVE")
            warn_cnt = sum(1 for i in recent_press if i.sentiment == "WARNING")
            if warn_cnt > 0:
                press_component = 15.0 if warn_cnt >= pos_cnt else 35.0
            elif pos_cnt > 0:
                press_component = 92.0

        # 5. Kader-Kontext (5%)
        context_component = 60.0
        if suspension_risk:
            context_component -= 40.0
        if has_injured_competitor:
            context_component += 35.0
        context_component = _clamp(context_component, 0.0, 100.0)

        total = (
            SCORING_WEIGHTS["startelf_workload"] * startelf_component
            + SCORING_WEIGHTS["performance"] * perf_component
            + SCORING_WEIGHTS["schedule"] * schedule_component
            + SCORING_WEIGHTS["press"] * press_component
            + SCORING_WEIGHTS["context"] * context_component
        )

        # Hard cap for unavailable players: SUSPENDED <= 30, INJURED <= 35
        if own_absence is not None:
            cap = 30.0 if own_absence.type == "SUSPENDED" else 35.0
            total = min(total, cap)

        return _clamp_int(total, 0, 100)

    def _has_recent_sentiment(
        self,
        press_items: list[PressItem],
        sentiment: str,
        ref_date: date,
        days: int = 5,
    ) -> bool:
        for item in press_items:
            if item.sentiment != sentiment:
                continue
            try:
                if (ref_date - date.fromisoformat(item.date)).days <= days:
                    return True
            except ValueError:
                continue
        return False

    def _build_summary_reason(
        self,
        verdict: Verdict,
        startelf_prob: int,
        workload: Workload,
        performance: Performance,
        upcoming_bl: list,
        has_warning_press: bool,
        has_positive_press: bool,
        suspension_risk: bool,
        has_injured_competitor: bool,
        own_absence: TeamUnavailablePlayer | None,
        predicted_xi_status: PredictedXiStatus = "UNKNOWN",
        position: Position = "MID",
    ) -> str:
        # Highest priority: clearly lead with the German absence reason
        if own_absence is not None:
            if own_absence.type == "SUSPENDED":
                reason = f"Fällt am kommenden Spieltag aus ({own_absence.reason})."
            else:
                has_specific_reason = own_absence.reason.strip().lower() not in {"verletzt", "ausfall"}
                if has_specific_reason and own_absence.expected_return:
                    candidate = f"Aktuell verletzt ({own_absence.reason}, Rückkehr: {own_absence.expected_return})."
                    reason = candidate if len(candidate) <= 120 else f"Aktuell verletzt ({own_absence.reason})."
                elif has_specific_reason:
                    reason = f"Aktuell verletzt ({own_absence.reason})."
                elif own_absence.expected_return:
                    reason = f"Aktuell verletzt (Rückkehr: {own_absence.expected_return})."
                else:
                    reason = "Aktuell verletzt und für den Spieltag keine Option."
            return reason[:117].rstrip() + "…" if len(reason) > 120 else reason

        avg_diff = (
            sum(fx.difficulty for fx in upcoming_bl[:3]) / len(upcoming_bl[:3])
            if upcoming_bl
            else 3.0
        )

        positives: list[str] = []
        negatives: list[str] = []

        if predicted_xi_status == "STARTER":
            positives.append("laut FotMob-Vorschau in der Startelf")
        elif predicted_xi_status == "BENCH":
            negatives.append("laut FotMob-Vorschau auf der Bank")

        if workload.rest_bonus:
            positives.append("Schonungs-Bonus unter der Woche")
        if startelf_prob >= 80:
            positives.append("hohe Startelf-Sicherheit")
        elif startelf_prob <= 35:
            negatives.append("geringe Startelf-Chance")

        if performance.index_score >= 72:
            positives.append("starker Performance-Index")
        elif performance.index_score <= 38:
            negatives.append("schwacher Performance-Trend")

        if position == "GK":
            if performance.luck_status == "OVERPERFORMING":
                positives.append("starkes Shot-Stopping (Tore verhindert)")
            elif performance.luck_status == "UNDERPERFORMING":
                negatives.append("unter Erwartung bei verhinderten Toren")
        else:
            if performance.luck_status == "UNDERPERFORMING":
                positives.append("Breakout-Potenzial laut xG/xA")
            elif performance.luck_status == "OVERPERFORMING":
                negatives.append("Regressionsrisiko über xG/xA")

        if avg_diff <= 2.3:
            positives.append("machbare nächste Gegner")
        elif avg_diff >= 3.8:
            negatives.append("schweres Bundesliga-Programm")

        if workload.risk_level == "HIGH":
            negatives.append("hohes Rotationsrisiko")
        if has_warning_press:
            negatives.append("Warnung aus aktueller Presse")
        if has_positive_press:
            positives.append("positives Trainer-Feedback")
        if suspension_risk:
            negatives.append("akute Gelbsperre droht")
        if has_injured_competitor:
            positives.append("Konkurrenz verletzt")

        def _ucfirst(text: str) -> str:
            return text[0].upper() + text[1:] if text else text

        if verdict == "BUY":
            drivers = positives[:2] or ["starke Gesamtwertung", "solide Startelf-Aussichten"]
            reason = (
                f"{_ucfirst(drivers[0])} und {drivers[1]}."
                if len(drivers) >= 2
                else f"{_ucfirst(drivers[0])}."
            )
        elif verdict == "AVOID":
            drivers = negatives[:2] or ["geringe Einsatzchancen", "unterdurchschnittlicher Index"]
            reason = (
                f"{_ucfirst(drivers[0])} und {drivers[1]} sprechen gegen einen Kauf."
                if len(drivers) >= 2
                else f"{_ucfirst(drivers[0])} spricht gegen einen Kauf."
            )
        else:
            pos_part = positives[0] if positives else "solide Basiswerte"
            neg_part = negatives[0] if negatives else "überschaubares Upside"
            reason = f"{_ucfirst(pos_part)}, aber {neg_part}."

        return reason[:117].rstrip() + "…" if len(reason) > 120 else reason
