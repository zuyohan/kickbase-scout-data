"""Unit tests for the multi-stage Kickbase Matchday Points Predictor (`points_predictor.py`)."""

from __future__ import annotations

from datetime import date

from src.collectors.context_collector import ContextBundle, ManualOverrides
from src.models import (
    CategoryScores,
    CategoryWeights,
    DefendingDetails,
    DisciplineDetails,
    DistributionDetails,
    GoalkeepingDetails,
    PassingDetails,
    Performance,
    PerformanceDetails,
    PlayerHealth,
    PossessionDetails,
    RawPlayerStats,
    ShootingDetails,
    TeamInfo,
    TeamLastMatch,
    TeamUnavailablePlayer,
    UpcomingBundesligaMatch,
    Workload,
)
from src.processors.points_predictor import predict_matchday_points
from src.processors.scoring_engine import ScoringEngine
from tests.test_scoring_engine import _make_base_schedule


def _make_star_forward() -> tuple[RawPlayerStats, Performance]:
    details = PerformanceDetails(
        shooting=ShootingDetails(
            goals=13,
            xg=11.4,
            xgot=12.1,
            non_penalty_xg=9.0,
            shots=54,
            shots_on_target=29,
            headed_shots=9,
        ),
        passing=PassingDetails(
            assists=4,
            xa=3.1,
            successful_passes=310,
            successful_passes_pct=81.5,
            accurate_long_balls=19,
            accurate_long_balls_pct=68.0,
            line_breaking_passes=44,
            chances_created=19,
            big_chances_created=5,
            successful_crosses=4,
            successful_crosses_pct=30.0,
        ),
        possession=PossessionDetails(
            successful_dribbles=12,
            successful_dribbles_pct=52.0,
            duels_won=56,
            duels_won_pct=53.0,
            aerial_duels_won=22,
            aerial_duels_won_pct=55.0,
            touches=485,
            touches_in_opp_box=82,
            dispossessed=14,
            fouls_won=18,
        ),
        defending=DefendingDetails(
            defensive_contributions=14,
            tackles=7,
            interceptions=3,
            fouls_committed=9,
            recoveries=26,
            possession_won_final_3rd=6,
            dribbled_past=5,
            clearances=7,
            clean_sheets=5,
            goals_conceded_on_pitch=10,
            xg_against_on_pitch=11.2,
        ),
        discipline=DisciplineDetails(yellow_cards=2, red_cards=0),
    )
    raw = RawPlayerStats(
        name="Harry Kane",
        team="FC Bayern München",
        team_short="FCB",
        position="FWD",
        games=14,
        starts=14,
        minutes=1210,
        goals=13,
        assists=4,
        xg=11.4,
        xa=3.1,
        shots=54,
        shots_on_target=29,
        yellow_cards=2,
        red_cards=0,
        performance_source="fotmob",
        performance_details=details,
    )
    perf = Performance(
        index_score=91,
        data_source="fotmob",
        minutes_played_season=1210,
        matches_played_season=14,
        luck_status="FAIR",
        goals_actual=13,
        xg=11.4,
        assists_actual=4,
        xa=3.1,
        set_piece_taker=True,
        category_scores=CategoryScores(shooting=96, passing=78, possession=84, defending=48, discipline=80),
        category_weights=CategoryWeights(shooting=45, passing=20, possession=22, defending=5, discipline=8),
        details=details,
    )
    return raw, perf


def _fit_health() -> PlayerHealth:
    return PlayerHealth(
        status="FIT",
        reason=None,
        expected_return=None,
        estimated_days_out=0,
        fit_for_next_bl_match="YES",
        prognosis_note="Voraussichtlich fit für ST 15.",
    )


def _fresh_workload() -> Workload:
    return Workload(
        risk_level="LOW",
        rest_bonus=False,
        minutes_last_7_days=90,
        minutes_last_14_days=180,
        rest_days_until_next_bl=6,
        recent_matches=[],
        upcoming_other_competitions=[],
    )


def test_suspended_and_ruled_out_injured_players_get_zero_minutes_and_zero_points() -> None:
    raw, perf = _make_star_forward()
    match = [UpcomingBundesligaMatch(matchday=15, opponent="SC Paderborn 07", is_home=True, difficulty=1)]

    suspended = predict_matchday_points(
        raw=raw,
        performance=perf,
        health=PlayerHealth(
            status="SUSPENDED",
            reason="Gelbsperre",
            expected_return="Nächstes Spiel",
            estimated_days_out=7,
            fit_for_next_bl_match="NO",
            prognosis_note="Gesperrt für ST 15 (Gelbsperre).",
        ),
        workload=_fresh_workload(),
        startelf_probability=0,
        upcoming_bl=match,
    )
    assert suspended.expected_minutes == 0
    assert suspended.expected_points == 0
    assert suspended.range_low == 0
    assert suspended.range_high == 0
    assert suspended.breakdown.raw_points == 0.0
    assert suspended.breakdown.scorer_points == 0.0
    assert suspended.breakdown.team_clean_sheet_bonus == 0.0
    assert suspended.breakdown.risk_adjustment == 0.0
    assert 3 <= len(suspended.factors) <= 5
    assert "Gesperrt" in suspended.factors[0]

    injured_no = predict_matchday_points(
        raw=raw,
        performance=perf,
        health=PlayerHealth(
            status="INJURED",
            reason="Muskelfaserriss",
            expected_return="Ende Januar 2027",
            estimated_days_out=25,
            fit_for_next_bl_match="NO",
            prognosis_note="Muskelfaserriss (~25 Tage) – fällt für ST 15 wohl aus.",
        ),
        workload=_fresh_workload(),
        startelf_probability=0,
        upcoming_bl=match,
    )
    assert injured_no.expected_minutes == 0
    assert injured_no.expected_points == 0
    assert injured_no.range_low == 0
    assert injured_no.range_high == 0
    assert 3 <= len(injured_no.factors) <= 5


def test_easy_home_matchup_significantly_outscores_hard_away_matchup_and_respects_range_bounds() -> None:
    raw, perf = _make_star_forward()
    teams = {
        "SC Paderborn 07": TeamInfo(
            team="SC Paderborn 07",
            team_short="SCP",
            last_match=TeamLastMatch(
                date="2026-12-21",
                competition="DFB-Pokal",
                opponent="VfB Stuttgart",
                is_home=False,
                result="1:2",
            ),
            unavailable_players=[
                TeamUnavailablePlayer(name="Max Abwehr", position="DEF", type="INJURED", reason="Knieverletzung"),
                TeamUnavailablePlayer(name="Tim Innen", position="DEF", type="SUSPENDED", reason="Rotsperre"),
            ],
        ),
        "Bayer 04 Leverkusen": TeamInfo(
            team="Bayer 04 Leverkusen",
            team_short="B04",
            last_match=TeamLastMatch(
                date="2026-12-14",
                competition="Bundesliga",
                opponent="FC Augsburg",
                is_home=True,
                result="3:0",
            ),
            unavailable_players=[],
        ),
    }

    easy_home = predict_matchday_points(
        raw=raw,
        performance=perf,
        health=_fit_health(),
        workload=_fresh_workload(),
        startelf_probability=95,
        upcoming_bl=[UpcomingBundesligaMatch(matchday=15, opponent="SC Paderborn 07", is_home=True, difficulty=1)],
        teams=teams,
        team_matches_season=14,
        next_bl_date=date(2026, 12, 24),
        ref_date=date(2026, 12, 22),
    )

    hard_away = predict_matchday_points(
        raw=raw,
        performance=perf,
        health=_fit_health(),
        workload=_fresh_workload(),
        startelf_probability=95,
        upcoming_bl=[UpcomingBundesligaMatch(matchday=15, opponent="Bayer 04 Leverkusen", is_home=False, difficulty=5)],
        teams=teams,
        team_matches_season=14,
        next_bl_date=date(2026, 12, 24),
        ref_date=date(2026, 12, 22),
    )

    # Easy home vs weakened relegation side must significantly outscore hard away vs title rival
    assert easy_home.expected_points >= hard_away.expected_points + 45
    assert easy_home.breakdown.scorer_points > hard_away.breakdown.scorer_points * 1.8
    assert easy_home.breakdown.team_clean_sheet_bonus > hard_away.breakdown.team_clean_sheet_bonus
    assert 150 <= easy_home.expected_points <= 230
    assert easy_home.confidence == "HIGH"
    assert easy_home.expected_minutes >= 75

    # Floor <= Expected <= Ceiling invariant holds strictly
    for pred in (easy_home, hard_away):
        assert pred.range_low <= pred.expected_points <= pred.range_high
        assert pred.range_low < pred.expected_points < pred.range_high
        assert 3 <= len(pred.factors) <= 5

    # Opponent defensive absences & Englische Woche reflected in factors
    assert any("Abwehr" in f or "Defensive" in f for f in easy_home.factors)


def test_doubtful_fitness_bayesian_small_sample_and_joker_roles() -> None:
    raw, perf = _make_star_forward()
    match = [UpcomingBundesligaMatch(matchday=15, opponent="1. FSV Mainz 05", is_home=True, difficulty=2)]

    # 1. Doubtful player: damped minutes, LOW confidence, lower expected points than fit
    fit_pred = predict_matchday_points(
        raw=raw,
        performance=perf,
        health=_fit_health(),
        workload=_fresh_workload(),
        startelf_probability=90,
        upcoming_bl=match,
    )
    doubtful_pred = predict_matchday_points(
        raw=raw,
        performance=perf,
        health=PlayerHealth(
            status="DOUBTFUL",
            reason="Angeschlagen",
            expected_return="Wenige Tage",
            estimated_days_out=4,
            fit_for_next_bl_match="MAYBE",
            prognosis_note="Angeschlagen – Einsatz am ST 15 fraglich.",
        ),
        workload=_fresh_workload(),
        startelf_probability=90,
        upcoming_bl=match,
    )
    assert doubtful_pred.confidence == "LOW"
    assert doubtful_pred.expected_minutes < fit_pred.expected_minutes
    assert doubtful_pred.expected_points < fit_pred.expected_points
    assert doubtful_pred.range_low <= doubtful_pred.expected_points <= doubtful_pred.range_high

    # 2. Small-sample cameo (< 270 min) with 1 lucky goal in 15 min must NOT produce unrealistic 200+ pts
    cameo_details = PerformanceDetails(
        shooting=ShootingDetails(goals=1, xg=0.55, shots=2, shots_on_target=1),
        passing=PassingDetails(successful_passes=9, successful_passes_pct=90.0),
        possession=PossessionDetails(duels_won=2, touches=14),
        defending=DefendingDetails(recoveries=1),
        discipline=DisciplineDetails(yellow_cards=0, red_cards=0),
    )
    cameo_raw = RawPlayerStats(
        name="Lucky Cameo",
        team="SV Werder Bremen",
        team_short="SVW",
        position="FWD",
        games=2,
        starts=0,
        minutes=20,
        goals=1,
        xg=0.55,
        performance_source="fotmob",
        performance_details=cameo_details,
    )
    cameo_perf = Performance(
        index_score=58,
        data_source="fotmob",
        minutes_played_season=20,
        matches_played_season=2,
        luck_status="FAIR",
        goals_actual=1,
        xg=0.55,
        assists_actual=0,
        xa=0.0,
        set_piece_taker=False,
        category_scores=CategoryScores(shooting=75, passing=50, possession=50, defending=45, discipline=85),
        category_weights=CategoryWeights(shooting=45, passing=20, possession=22, defending=5, discipline=8),
        details=cameo_details,
    )
    joker_pred = predict_matchday_points(
        raw=cameo_raw,
        performance=cameo_perf,
        health=_fit_health(),
        workload=_fresh_workload(),
        startelf_probability=15,
        upcoming_bl=match,
        team_matches_season=14,
    )
    assert joker_pred.confidence == "LOW"
    assert 10 <= joker_pred.expected_minutes <= 35
    assert 10 <= joker_pred.expected_points <= 55
    assert joker_pred.range_low <= joker_pred.expected_points <= joker_pred.range_high


def test_goalkeeper_clean_sheet_and_scoring_engine_integration() -> None:
    gk_details = PerformanceDetails(
        goalkeeping=GoalkeepingDetails(
            saves=45,
            save_percentage=76.5,
            goals_conceded=12,
            goals_prevented=2.8,
            clean_sheets=6,
            penalties_saved=1,
            penalties_conceded=1,
            penalty_save_percentage=50.0,
            errors_led_to_goal=0,
            acted_as_sweeper=14,
            high_claims=15,
        ),
        distribution=DistributionDetails(
            successful_passes=390,
            pass_accuracy_pct=82.0,
            accurate_long_balls=78,
            long_ball_accuracy_pct=56.0,
            expected_assists=0.08,
        ),
        passing=PassingDetails(
            successful_passes=390,
            successful_passes_pct=82.0,
            accurate_long_balls=78,
            accurate_long_balls_pct=56.0,
        ),
        defending=DefendingDetails(
            recoveries=105,
            clearances=11,
            clean_sheets=6,
            goals_conceded_on_pitch=12,
        ),
        discipline=DisciplineDetails(yellow_cards=1, red_cards=0),
    )
    gk_raw = RawPlayerStats(
        name="Gregor Kobel",
        team="Bayer 04 Leverkusen",
        team_short="B04",
        position="GK",
        games=14,
        starts=14,
        minutes=1260,
        saves=45,
        save_percentage=76.5,
        goals_prevented=2.8,
        yellow_cards=1,
        performance_source="fotmob",
        performance_details=gk_details,
    )

    engine = ScoringEngine()
    schedule = _make_base_schedule()
    record = engine.score_single_player(
        raw=gk_raw,
        schedule=schedule,
        context=ContextBundle(overrides=ManualOverrides()),
        press_items=[],
        ref_date=date(2026, 12, 22),
    )

    assert record.performance.category_weights.shooting == 0
    assert record.performance.category_weights.possession == 0
    assert record.performance.category_weights.goalkeeping == 70
    assert record.performance.category_weights.distribution == 20
    assert record.performance.category_weights.discipline == 10
    assert sum(v for v in record.performance.category_weights.model_dump().values() if v is not None) == 100

    assert record.prediction is not None
    assert record.prediction.next_matchday == 15
    assert record.prediction.next_opponent == "SC Paderborn 07"
    assert record.prediction.is_home is True
    assert record.prediction.opponent_difficulty == 1
    assert record.prediction.expected_minutes >= 75
    assert 70 <= record.prediction.expected_points <= 165
    assert record.prediction.range_low <= record.prediction.expected_points <= record.prediction.range_high
    assert 3 <= len(record.prediction.factors) <= 5

    # Verify new GK metrics (`errors_led_to_goal`, `high_claims`, `acted_as_sweeper`) directly affect raw_points
    error_prone_details = gk_details.model_copy(
        update={
            "goalkeeping": gk_details.goalkeeping.model_copy(
                update={"errors_led_to_goal": 4, "high_claims": 1, "acted_as_sweeper": 1}
            )
        }
    )
    error_prone_raw = RawPlayerStats(
        name="Error Keeper",
        team="Bayer 04 Leverkusen",
        team_short="B04",
        position="GK",
        games=14,
        starts=14,
        minutes=1260,
        saves=45,
        save_percentage=76.5,
        goals_prevented=2.8,
        yellow_cards=1,
        performance_source="fotmob",
        performance_details=error_prone_details,
    )
    error_record = engine.score_single_player(
        raw=error_prone_raw,
        schedule=schedule,
        context=ContextBundle(overrides=ManualOverrides()),
        press_items=[],
        ref_date=date(2026, 12, 22),
    )
    assert error_record.prediction is not None
    assert record.prediction.breakdown.raw_points > error_record.prediction.breakdown.raw_points + 8.0
    assert record.prediction.expected_points > error_record.prediction.expected_points + 8
