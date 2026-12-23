"""Unit tests for dynamic 6-category scoring, null redistribution, position weights & FotMob parser."""

from __future__ import annotations

from datetime import date

from src.collectors.context_collector import ContextBundle, ManualOverrides
from src.collectors.fotmob_collector import parse_fotmob_player_page_data
from src.collectors.schedule_collector import compute_opponent_difficulty
from src.models import (
    CategoryScores,
    DefendingDetails,
    DisciplineDetails,
    InjuredCompetitor,
    PassingDetails,
    PerformanceDetails,
    PhysicalDetails,
    PlayerAppearance,
    PossessionDetails,
    PressItem,
    RawPlayerStats,
    ScheduleBundle,
    ShootingDetails,
    TeamFixture,
    TeamStanding,
    UpcomingBundesligaMatch,
    UpcomingOtherCompetition,
)
from src.processors.scoring_engine import (
    ScoringEngine,
    combine_category_scores,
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


def test_position_specific_weights_and_null_redistribution() -> None:
    # FW: shooting 35%, possession 20%, passing 20%, physical 15%, defending 5%, discipline 5%
    full_fw = CategoryScores(shooting=90, physical=70, passing=80, possession=80, defending=40, discipline=60)
    # 90*0.35 + 70*0.15 + 80*0.20 + 80*0.20 + 40*0.05 + 60*0.05 = 31.5 + 10.5 + 16 + 16 + 2 + 3 = 79
    assert combine_category_scores(full_fw, "FW") == 79

    # Missing physical (None) -> remaining 85% weight redistributed dynamically:
    # (90*0.35 + 80*0.20 + 80*0.20 + 40*0.05 + 60*0.05) / 0.85 = 68.5 / 0.85 = 80.58 -> 81
    no_phys_fw = CategoryScores(shooting=90, physical=None, passing=80, possession=80, defending=40, discipline=60)
    assert combine_category_scores(no_phys_fw, "FW") == 81

    # Same scores weighted as DEF (defending 35%, passing 25%, possession 15%, physical 15%, shooting 5%, discipline 5%)
    # must produce a significantly lower score than FW because defending is only 40 while shooting is 90!
    assert combine_category_scores(no_phys_fw, "DEF") < combine_category_scores(no_phys_fw, "FW")

    # GK: defending 60%, passing 25%, discipline 15% (ignores shooting/possession/physical)
    gk_partial = CategoryScores(shooting=10, physical=None, passing=60, possession=10, defending=80, discipline=None)
    # (80*0.60 + 60*0.25) / 0.85 = 63 / 0.85 = 74.12 -> 74
    assert combine_category_scores(gk_partial, "GK") == 74

    # All categories None -> 0
    assert combine_category_scores(CategoryScores(), "MF") == 0


def test_luck_status_and_verdict_boundaries() -> None:
    assert compute_luck_status(10, 4, 6.0, 4.0) == "OVERPERFORMING"
    assert compute_luck_status(2, 1, 5.5, 2.0) == "UNDERPERFORMING"
    assert compute_luck_status(6, 5, 5.2, 4.9) == "FAIR"
    assert compute_luck_status(10, 5, 0.0, 0.0, has_expected_stats=False) == "FAIR"

    assert compute_verdict(72) == "BUY"
    assert compute_verdict(71) == "WATCH"
    assert compute_verdict(50) == "WATCH"
    assert compute_verdict(49) == "AVOID"


def test_opponent_difficulty_home_away_adjustment() -> None:
    assert compute_opponent_difficulty(5.5, 0.7, 5.5, own_is_home=False) == 5
    assert compute_opponent_difficulty(0.7, 0.7, 5.5, own_is_home=True) == 1
    assert compute_opponent_difficulty(3.1, 0.7, 5.5, own_is_home=True) < compute_opponent_difficulty(
        3.1, 0.7, 5.5, own_is_home=False
    )


def test_cohort_scoring_and_low_minute_damping() -> None:
    engine = ScoringEngine()
    schedule = _make_base_schedule()
    context = ContextBundle(overrides=ManualOverrides())
    ref_date = date(2026, 12, 22)

    def _make_fw(name: str, mins: int, goals: int, xg: float, shots: int, passes: int) -> RawPlayerStats:
        scale = max(0.05, mins / 900.0)
        return RawPlayerStats(
            name=name,
            team="Bayer 04 Leverkusen",
            team_short="B04",
            position="FW",
            games=max(1, mins // 80) if mins > 0 else 0,
            starts=max(1, mins // 85) if mins >= 90 else 0,
            minutes=mins,
            goals=goals,
            xg=xg,
            shots=shots,
            performance_source="fotmob",
            performance_details=PerformanceDetails(
                shooting=ShootingDetails(goals=goals, xg=xg, xgot=xg, non_penalty_xg=xg, shots=shots, shots_on_target=max(0, shots // 2)),
                physical=PhysicalDetails(),  # Honestly None -> must become category_scores.physical = None!
                passing=PassingDetails(
                    assists=max(0, int(round(2 * scale))),
                    xa=round(1.8 * scale, 2),
                    successful_passes=passes,
                    successful_passes_pct=82.0,
                    chances_created=max(0, int(round(14 * scale))),
                ),
                possession=PossessionDetails(
                    duels_won=max(1, int(round(35 * scale))),
                    duels_won_pct=52.0,
                    touches=max(10, int(round(260 * scale))),
                    touches_in_opp_box=max(1, int(round(40 * scale))),
                ),
                defending=DefendingDetails(
                    tackles=max(0, int(round(6 * scale))),
                    recoveries=max(0, int(round(18 * scale))),
                    fouls_committed=max(0, int(round(5 * scale))),
                ),
                discipline=DisciplineDetails(yellow_cards=1 if mins >= 300 else 0, red_cards=0),
            ),
        )

    star_fw = _make_fw("Star Stürmer", 1080, 11, 9.8, 48, 280)
    avg_fw = _make_fw("Solider Stürmer", 900, 4, 4.0, 22, 180)
    weak_fw = _make_fw("Schwacher Stürmer", 720, 1, 1.2, 8, 90)
    cameo_fw = _make_fw("Joker Stürmer", 45, 1, 0.5, 3, 20)  # < 180 min -> dampened!
    zero_fw = RawPlayerStats(name="Bank Stürmer", team="Bayer 04 Leverkusen", team_short="B04", position="FW", games=0, minutes=0, performance_source="fotmob")

    scored = engine.score_players([star_fw, avg_fw, weak_fw, cameo_fw, zero_fw], schedule, context, {}, None)
    by_name = {p.name: p for p in scored}

    assert by_name["Star Stürmer"].performance.index_score > by_name["Solider Stürmer"].performance.index_score
    assert by_name["Solider Stürmer"].performance.index_score > by_name["Schwacher Stürmer"].performance.index_score
    # Physical had no live stats -> strictly None!
    assert by_name["Star Stürmer"].performance.category_scores.physical is None
    assert by_name["Star Stürmer"].performance.details.physical.top_speed_kmh is None
    # < 180 min cameo must not outscore full-season star
    assert by_name["Joker Stürmer"].performance.index_score < by_name["Star Stürmer"].performance.index_score
    # 0-minute player -> index 0 and all category_scores None
    assert by_name["Bank Stürmer"].performance.index_score == 0
    assert by_name["Bank Stürmer"].performance.category_scores.shooting is None


def test_fotmob_ssr_parser_maps_live_fields_and_keeps_missing_null() -> None:
    sample_page_data = {
        "mainLeague": {"leagueId": 54, "leagueName": "Bundesliga", "season": "2026/2027"},
        "firstSeasonStats": {
            "topStatCard": {
                "items": [
                    {"localizedTitleId": "minutes_played", "statValue": "990"},
                    {"localizedTitleId": "matches_uppercase", "statValue": "12"},
                    {"localizedTitleId": "player_started_matches", "statValue": "11"},
                ]
            },
            "statsSection": {
                "items": [
                    {
                        "title": "Shooting",
                        "items": [
                            {"localizedTitleId": "goals", "statValue": "5"},
                            {"localizedTitleId": "expected_goals", "statValue": "4.32"},
                            {"localizedTitleId": "expected_goals_on_target", "statValue": "4.80"},
                            {"localizedTitleId": "shots", "statValue": "31"},
                            {"localizedTitleId": "ShotsOnTarget", "statValue": "14"},
                        ],
                    },
                    {
                        "title": "Passing",
                        "items": [
                            {"localizedTitleId": "assists", "statValue": "4"},
                            {"localizedTitleId": "expected_assists", "statValue": "3.15"},
                            {"localizedTitleId": "successful_passes", "statValue": "412"},
                            {"localizedTitleId": "successful_passes_accuracy", "statValue": "86.5"},
                            {"localizedTitleId": "line_breaking_passes", "statValue": "67"},
                            {"localizedTitleId": "crosses_succeeeded", "statValue": "12"},
                            {"localizedTitleId": "crosses_succeeeded_accuracy", "statValue": "33.3"},
                        ],
                    },
                    {
                        "title": "Discipline",
                        "items": [
                            {"localizedTitleId": "yellow_cards", "statValue": "2"},
                            {"localizedTitleId": "red_cards", "statValue": "0"},
                        ],
                    },
                ]
            },
        },
    }

    rec = RawPlayerStats(name="Test Spieler", team="FC Bayern München", team_short="FCB", position="MF")
    ok = parse_fotmob_player_page_data(sample_page_data, rec)
    assert ok is True
    assert rec.performance_source == "fotmob"
    assert rec.minutes == 990
    assert rec.games == 12
    assert rec.starts == 11
    assert rec.performance_details.shooting.xgot == 4.8
    assert rec.performance_details.shooting.headed_shots is None  # Honestly omitted!
    assert rec.performance_details.physical.top_speed_kmh is None  # Honestly omitted!
    assert rec.performance_details.passing.line_breaking_passes == 67
    assert rec.performance_details.passing.successful_crosses == 12
    assert rec.performance_details.passing.successful_crosses_pct == 33.3
    assert rec.performance_details.discipline.yellow_cards == 2
    assert rec.performance_details.discipline.red_cards == 0

    # Verify physical metrics meter -> km conversion when FotMob provides physical stats
    phys_page = {
        "mainLeague": {"leagueId": 54, "leagueName": "Bundesliga", "season": "2026/2027"},
        "firstSeasonStats": {
            "statsSection": {
                "items": [
                    {
                        "title": "Physical",
                        "items": [
                            {"localizedTitleId": "physical_metrics_topspeed", "statValue": "33.8"},
                            {"localizedTitleId": "physical_metrics_distance_covered", "statValue": "11167.3 m"},
                            {"localizedTitleId": "physical_metrics_running", "statValue": "2974.7 m"},
                            {"localizedTitleId": "physical_metrics_sprinting", "statValue": "120.9 m"},
                            {"localizedTitleId": "physical_metrics_number_of_sprints", "statValue": "18"},
                        ],
                    }
                ]
            }
        },
    }
    rec_phys = RawPlayerStats(name="Speed Spieler", team="1. FC Köln", team_short="KOE", position="FW")
    assert parse_fotmob_player_page_data(phys_page, rec_phys) is True
    assert rec_phys.performance_details.physical.top_speed_kmh == 33.8
    assert rec_phys.performance_details.physical.distance_covered_km == 11.17
    assert rec_phys.performance_details.physical.running_km == 2.97
    assert rec_phys.performance_details.physical.sprinting_km == 0.12
    assert rec_phys.performance_details.physical.sprints == 18


def test_rest_bonus_and_warning_press_affect_buy_score() -> None:
    engine = ScoringEngine()
    schedule = _make_base_schedule()
    ref_date = date(2026, 12, 22)

    rested = RawPlayerStats(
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
        performance_source="fotmob",
        performance_details=PerformanceDetails(
            shooting=ShootingDetails(goals=6, xg=5.6, xgot=6.0, non_penalty_xg=5.6, shots=40, shots_on_target=19),
            passing=PassingDetails(assists=7, xa=6.5, successful_passes=680, successful_passes_pct=87.5, line_breaking_passes=115, chances_created=42, big_chances_created=9),
            possession=PossessionDetails(successful_dribbles=34, successful_dribbles_pct=58.0, duels_won=74, duels_won_pct=54.0, touches=1020, touches_in_opp_box=78),
            defending=DefendingDetails(defensive_contributions=28, tackles=14, interceptions=8, recoveries=52, clean_sheets=4),
            discipline=DisciplineDetails(yellow_cards=2, red_cards=0),
        ),
        recent_appearances=[
            PlayerAppearance("2026-12-19", "DFB-Pokal", "VfB Stuttgart", 0, False),
            PlayerAppearance("2026-12-15", "Bundesliga", "FC Augsburg", 90, True),
            PlayerAppearance("2026-12-08", "Bundesliga", "SC Freiburg", 88, True),
            PlayerAppearance("2026-12-01", "Bundesliga", "SV Werder Bremen", 90, True),
        ],
    )

    p_key = player_match_key(rested.name, rested.team_short)
    context = ContextBundle(
        overrides=ManualOverrides(kickbase_ids={"florian wirtz": "1234"}),
        injured_competitors_by_player_key={
            p_key: [InjuredCompetitor(name="Jonas Hofmann", status="Verletzt", expected_return="Mitte Januar")]
        },
    )
    press = [PressItem(date="2026-12-21", source="Kicker", sentiment="POSITIVE", bullet="Trainer lobt Frische.")]

    rec = engine.score_single_player(rested, schedule, context, press, ref_date)
    assert rec.workload.rest_bonus is True
    assert rec.recommendation.verdict == "BUY"
    assert rec.recommendation.buy_score >= 72
    assert rec.performance.data_source == "fotmob"
