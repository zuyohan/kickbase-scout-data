"""Unit tests for the Kickbase ScoringEngine (workload, rest bonus, startelf, luck, buy_score)."""

from __future__ import annotations

from datetime import date

from src.collectors.context_collector import ContextBundle, ManualOverrides
from src.collectors.schedule_collector import compute_opponent_difficulty
from src.models import (
    InjuredCompetitor,
    PlayerAppearance,
    PressItem,
    RawPlayerStats,
    ScheduleBundle,
    TeamFixture,
    TeamStanding,
    UpcomingBundesligaMatch,
    UpcomingOtherCompetition,
)
from src.processors.scoring_engine import (
    ScoringEngine,
    compute_luck_status,
    compute_verdict,
)
from src.utils.matching import player_match_key


def _make_base_schedule() -> ScheduleBundle:
    standings = {
        "B04": TeamStanding("Bayer 04 Leverkusen", "B04", 14, 33, 34, 14, 20, 1, 5.57),
        "FCB": TeamStanding("FC Bayern München", "FCB", 14, 31, 38, 16, 22, 2, 5.37),
        "SCP": TeamStanding("SC Paderborn 07", "SCP", 14, 10, 14, 31, -17, 17, 0.70),
    }
    return ScheduleBundle(
        season=2026,
        current_matchday=15,
        standings=standings,
        recent_matches_by_team={
            "B04": [
                TeamFixture("2026-12-19", "2026-12-19T14:30:00Z", "DFB-Pokal", "B04", "VfB Stuttgart", "VFB", True, True),
                TeamFixture("2026-12-15", "2026-12-15T14:30:00Z", "Bundesliga", "B04", "FC Augsburg", "FCA", True, True, 14),
            ],
            "FCB": [
                TeamFixture("2026-12-20", "2026-12-20T19:30:00Z", "Champions League", "FCB", "Inter Mailand", "INT", False, True),
                TeamFixture("2026-12-17", "2026-12-17T14:30:00Z", "Bundesliga", "FCB", "RB Leipzig", "RBL", True, True, 14),
            ],
        },
        upcoming_bl_by_team={
            "B04": [
                UpcomingBundesligaMatch(matchday=15, opponent="SC Paderborn 07", is_home=True, difficulty=1),
                UpcomingBundesligaMatch(matchday=16, opponent="1. FSV Mainz 05", is_home=True, difficulty=2),
                UpcomingBundesligaMatch(matchday=17, opponent="FC Augsburg", is_home=False, difficulty=2),
            ],
            "FCB": [
                UpcomingBundesligaMatch(matchday=15, opponent="Bayer 04 Leverkusen", is_home=False, difficulty=5),
                UpcomingBundesligaMatch(matchday=16, opponent="Borussia Dortmund", is_home=False, difficulty=5),
                UpcomingBundesligaMatch(matchday=17, opponent="RB Leipzig", is_home=False, difficulty=4),
            ],
        },
        upcoming_other_by_team={
            "B04": [
                UpcomingOtherCompetition(
                    date="2026-12-30",
                    competition="Champions League",
                    opponent="Inter Mailand",
                    is_home=False,
                )
            ],
            "FCB": [
                UpcomingOtherCompetition(
                    date="2026-12-26",
                    competition="Champions League",
                    opponent="FC Arsenal",
                    is_home=True,
                )
            ],
        },
        rest_days_by_team={"B04": 5, "FCB": 3},
        next_bl_date_by_team={"B04": "2026-12-24", "FCB": "2026-12-23"},
    )


def test_luck_status_and_verdict_boundaries() -> None:
    assert compute_luck_status(10, 4, 6.0, 4.0) == "OVERPERFORMING"
    assert compute_luck_status(2, 1, 5.5, 2.0) == "UNDERPERFORMING"
    assert compute_luck_status(6, 5, 5.2, 4.9) == "FAIR"

    assert compute_verdict(72) == "BUY"
    assert compute_verdict(71) == "WATCH"
    assert compute_verdict(50) == "WATCH"
    assert compute_verdict(49) == "AVOID"


def test_opponent_difficulty_home_away_adjustment() -> None:
    # Strongest opponent away -> 5, weakest opponent at home -> 1
    assert compute_opponent_difficulty(5.5, 0.7, 5.5, own_is_home=False) == 5
    assert compute_opponent_difficulty(0.7, 0.7, 5.5, own_is_home=True) == 1
    # Mid-table opponent: home easier than away
    home_d = compute_opponent_difficulty(3.1, 0.7, 5.5, own_is_home=True)
    away_d = compute_opponent_difficulty(3.1, 0.7, 5.5, own_is_home=False)
    assert home_d < away_d


def test_rest_bonus_and_high_buy_score() -> None:
    engine = ScoringEngine()
    schedule = _make_base_schedule()
    ref_date = date(2026, 12, 22)

    wirtz = RawPlayerStats(
        name="Florian Wirtz",
        team="Bayer 04 Leverkusen",
        team_short="B04",
        position="MF",
        games=14,
        starts=13,
        minutes=1170,
        goals=6,
        assists=7,
        xg=5.6,
        xa=6.5,
        shots=42,
        key_passes=44,
        yellow_cards=2,
        recent_appearances=[
            # Rested in DFB-Pokal (0 min within last 5 days)
            PlayerAppearance("2026-12-19", "DFB-Pokal", "VfB Stuttgart", 0, False),
            PlayerAppearance("2026-12-15", "Bundesliga", "FC Augsburg", 90, True),
            PlayerAppearance("2026-12-08", "Bundesliga", "SC Freiburg", 88, True),
            PlayerAppearance("2026-12-01", "Bundesliga", "SV Werder Bremen", 90, True),
            PlayerAppearance("2026-11-24", "Bundesliga", "TSG Hoffenheim", 84, True),
        ],
    )

    p_key = player_match_key(wirtz.name, wirtz.team_short)
    context = ContextBundle(
        overrides=ManualOverrides(
            kickbase_ids={"florian wirtz": "1234"},
            set_piece_takers={"florian wirtz"},
        ),
        self_injured_keys=set(),
        injured_competitors_by_player_key={
            p_key: [InjuredCompetitor(name="Jonas Hofmann", status="Verletzt", expected_return="Mitte Januar")]
        },
    )
    press = [
        PressItem(
            date="2026-12-21",
            source="Kicker",
            sentiment="POSITIVE",
            bullet="Trainer lobt Frische nach Pokal-Pause und bestätigt Startelf-Rolle.",
        )
    ]

    record = engine.score_single_player(wirtz, schedule, context, press, ref_date)
    assert record.kickbase_id == "1234"
    assert record.short_name == "F. Wirtz"
    assert record.workload.rest_bonus is True
    assert record.workload.risk_level == "LOW"
    assert record.recommendation.startelf_probability >= 90
    assert record.recommendation.verdict == "BUY"
    assert record.recommendation.buy_score >= 72
    assert len(record.recommendation.summary_reason) <= 120


def test_high_workload_and_warning_press_penalize_startelf_and_score() -> None:
    engine = ScoringEngine()
    schedule = _make_base_schedule()
    ref_date = date(2026, 12, 22)

    tired_player = RawPlayerStats(
        name="Leon Goretzka",
        team="FC Bayern München",
        team_short="FCB",
        position="MF",
        games=12,
        starts=9,
        minutes=840,
        goals=1,
        assists=1,
        xg=1.1,
        xa=1.0,
        shots=10,
        key_passes=9,
        yellow_cards=4,
        recent_appearances=[
            PlayerAppearance("2026-12-20", "Champions League", "Inter Mailand", 90, True),
            PlayerAppearance("2026-12-17", "Bundesliga", "RB Leipzig", 90, True),
            PlayerAppearance("2026-12-10", "Bundesliga", "VfB Stuttgart", 78, True),
        ],
    )

    context = ContextBundle(overrides=ManualOverrides())
    warning_press = [
        PressItem(
            date="2026-12-21",
            source="Kicker",
            sentiment="WARNING",
            bullet="Belastungssteuerung angedeutet — Rotation nach CL-Abend wahrscheinlich.",
        )
    ]

    record = engine.score_single_player(tired_player, schedule, context, warning_press, ref_date)
    assert record.workload.risk_level == "HIGH"
    assert record.workload.rest_bonus is False
    assert record.workload.minutes_last_7_days == 180
    assert record.context.suspension_risk is True
    assert record.recommendation.startelf_probability <= 55
    assert record.recommendation.verdict == "AVOID"
