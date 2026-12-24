"""Unit tests for dynamic 5-category position-weighted scoring, null redistribution & FotMob parser."""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path

from src.collectors.context_collector import ContextBundle, ManualOverrides
from src.collectors.fotmob_collector import (
    apply_position_overrides,
    load_position_overrides,
    map_fotmob_detail_position,
    parse_fotmob_player_page_data,
)
from src.collectors.schedule_collector import compute_opponent_difficulty
from src.models import (
    CategoryScores,
    CategoryWeights,
    DefendingDetails,
    DisciplineDetails,
    InjuredCompetitor,
    PassingDetails,
    PerformanceDetails,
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
    compute_upside_bonus,
    compute_verdict,
    compute_weighted_category_index,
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
    # 1. Explicit striker proof from specification:
    # FWD: shooting 45%, possession 22%, passing 20%, discipline 8%, defending 5%
    # 90*0.45 + 32*0.22 + 33*0.20 + 82*0.08 + 21*0.05 = 40.5 + 7.04 + 6.60 + 6.56 + 1.05 = 61.75 -> 62
    striker_scores = CategoryScores(
        shooting=90,
        defending=21,
        passing=33,
        possession=32,
        discipline=82,
    )
    fwd_idx, fwd_weights = compute_weighted_category_index(striker_scores, "FWD")
    assert fwd_idx == 62
    assert fwd_weights == CategoryWeights(
        shooting=45,
        passing=20,
        possession=22,
        defending=5,
        discipline=8,
    )
    assert sum(fwd_weights.model_dump().values()) == 100

    # Same scores weighted as DEF (defending 45%, passing 25%, possession 15%, discipline 10%, shooting 5%):
    # 21*0.45 + 33*0.25 + 32*0.15 + 82*0.10 + 90*0.05 = 9.45 + 8.25 + 4.80 + 8.20 + 4.50 = 35.2 -> 35
    def_idx, def_weights = compute_weighted_category_index(striker_scores, "DEF")
    assert def_idx == 35
    assert def_weights == CategoryWeights(
        shooting=5,
        passing=25,
        possession=15,
        defending=45,
        discipline=10,
    )
    assert def_idx < fwd_idx

    # MID weights: passing 35%, possession 25%, shooting 18%, defending 15%, discipline 7%
    mid_idx, mid_weights = compute_weighted_category_index(striker_scores, "MID")
    # 33*0.35 + 32*0.25 + 90*0.18 + 21*0.15 + 82*0.07 = 11.55 + 8.0 + 16.2 + 3.15 + 5.74 = 44.64 -> 45
    assert mid_idx == 45
    assert mid_weights == CategoryWeights(
        shooting=18,
        passing=35,
        possession=25,
        defending=15,
        discipline=7,
    )

    # 2. Missing (`None`) category rescaled proportionally to 100% (never treated as 0!):
    # FWD without defending (base sum = 0.95):
    # (90*0.45 + 32*0.22 + 33*0.20 + 82*0.08) / 0.95 = 60.70 / 0.95 = 63.89 -> 64
    fwd_no_def = CategoryScores(
        shooting=90,
        defending=None,
        passing=33,
        possession=32,
        discipline=82,
    )
    no_def_idx, no_def_weights = compute_weighted_category_index(fwd_no_def, "FWD")
    assert no_def_idx == 64
    assert no_def_weights.defending == 0
    assert sum(no_def_weights.model_dump().values()) == 100
    assert no_def_weights.shooting == 47

    # 3. GK: defending 65%, passing 25%, discipline 10% (ignores shooting & possession = 0%)
    # With discipline=None -> active sum 0.90 -> (80*0.65 + 60*0.25) / 0.90 = 67 / 0.90 = 74.44 -> 74
    gk_partial = CategoryScores(shooting=10, passing=60, possession=10, defending=80, discipline=None)
    gk_idx, gk_weights = compute_weighted_category_index(gk_partial, "GK")
    assert gk_idx == 74
    assert gk_weights == CategoryWeights(
        shooting=0,
        passing=28,
        possession=0,
        defending=72,
        discipline=0,
    )

    # 4. All categories None -> index 0 and all weights 0
    empty_idx, empty_weights = compute_weighted_category_index(CategoryScores(), "MID")
    assert empty_idx == 0
    assert empty_weights == CategoryWeights()
    assert combine_category_scores(CategoryScores(), "MID") == 0


def test_asymmetric_upside_bonus_rewards_offensive_def_without_penalizing_classic_def() -> None:
    # 1. Offensive wing-back DEF (e.g. Grimaldo profile) -> strong positive bonus (up to +12)
    off_def_scores = CategoryScores(shooting=88, passing=90, possession=76, defending=70, discipline=80)
    exact_off, bonus_off, label_off = compute_upside_bonus(
        category_scores=off_def_scores,
        position="DEF",
        goals=5,
        xg=4.2,
        assists=5,
        xa=4.8,
        minutes_played_season=1080,  # 12 * 90 -> scorer/90 ~ 0.79 -> full +6 scorer + ~4.2 shooting + ~1.6 passing -> ~11.8 -> +12
    )
    assert exact_off >= 10.0
    assert bonus_off == 12
    assert label_off == "Offensiv-Bonus"

    # 2. Classic stay-at-home CB (strong defending, very low shooting/scorer output) -> EXACTLY 0, NEVER negative!
    classic_def_scores = CategoryScores(shooting=18, passing=72, possession=58, defending=90, discipline=85)
    exact_classic, bonus_classic, label_classic = compute_upside_bonus(
        category_scores=classic_def_scores,
        position="DEF",
        goals=0,
        xg=0.3,
        assists=0,
        xa=0.1,
        minutes_played_season=1080,
    )
    assert exact_classic == 0.0
    assert bonus_classic == 0
    assert label_classic is None

    # 3. MID cap (+8), FWD cap (+6), GK cap (+4)
    _, mid_bonus, mid_label = compute_upside_bonus(
        category_scores=CategoryScores(shooting=95, passing=85, possession=80, defending=60, discipline=85),
        position="MID",
        goals=9,
        xg=8.0,
        assists=7,
        xa=6.5,
        minutes_played_season=1080,
    )
    assert mid_bonus == 8
    assert mid_label == "Scorer-Bonus"

    _, mid_def_bonus, mid_def_label = compute_upside_bonus(
        category_scores=CategoryScores(shooting=45, passing=80, possession=75, defending=95, discipline=85),
        position="MID",
        goals=0,
        xg=0.4,
        assists=1,
        xa=1.0,
        minutes_played_season=1080,
    )
    assert mid_def_bonus >= 3
    assert mid_def_label == "Rohpunkte-Bonus"

    _, fwd_bonus, fwd_label = compute_upside_bonus(
        category_scores=CategoryScores(shooting=90, passing=98, possession=82, defending=98, discipline=80),
        position="FWD",
        goals=10,
        xg=9.0,
        assists=6,
        xa=5.0,
        minutes_played_season=1080,
    )
    assert fwd_bonus == 6
    assert fwd_label == "Vorbereiter-Bonus"

    _, gk_bonus, gk_label = compute_upside_bonus(
        category_scores=CategoryScores(shooting=None, passing=95, possession=None, defending=85, discipline=90),
        position="GK",
        minutes_played_season=1080,
    )
    assert gk_bonus >= 3
    assert gk_label == "Spieleröffnungs-Bonus"

    # Low-minute (< 270 min) damping prevents 20-min cameo explosion
    _, cameo_bonus, _ = compute_upside_bonus(
        category_scores=CategoryScores(shooting=55, passing=60, possession=55, defending=60, discipline=85),
        position="DEF",
        goals=1,
        xg=0.6,
        assists=0,
        xa=0.1,
        minutes_played_season=25,
    )
    assert cameo_bonus == 0


def test_fotmob_detail_position_mapping_and_position_overrides(tmp_path: Path) -> None:
    assert map_fotmob_detail_position("GK") == "GK"
    for def_label in ("CB", "LB", "RB", "LWB", "RWB", "Defender", "Center-Back", "Left Wing-Back"):
        assert map_fotmob_detail_position(def_label) == "DEF", def_label
    for mid_label in ("CDM", "CM", "CAM", "LM", "RM", "Midfielder", "Defensive Midfielder", "Attacking Midfielder"):
        assert map_fotmob_detail_position(mid_label) == "MID", mid_label
    for fwd_label in ("ST", "CF", "LW", "RW", "Attacker", "Forward", "Right Winger", "Striker"):
        assert map_fotmob_detail_position(fwd_label) == "FWD", fwd_label

    override_file = tmp_path / "position_overrides.json"
    override_file.write_text(json.dumps({"Michael Olise": "MID"}), encoding="utf-8")
    overrides = load_position_overrides(override_file)

    olise = RawPlayerStats(name="Michael Olise", team="FC Bayern München", team_short="FCB", position="FWD")
    applied = apply_position_overrides([olise], overrides=overrides)
    assert applied == 1
    assert olise.position == "MID"
    assert olise.position_overridden is True

    # Even if FotMob player page reports Right Winger, explicit override stays MID!
    parse_fotmob_player_page_data(
        {
            "positionDescription": {"primaryPosition": {"label": "Right Winger"}},
            "mainLeague": {"leagueId": 54},
        },
        olise,
    )
    assert olise.position == "MID"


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
            position="FWD",
            games=max(1, mins // 80) if mins > 0 else 0,
            starts=max(1, mins // 85) if mins >= 90 else 0,
            minutes=mins,
            goals=goals,
            xg=xg,
            shots=shots,
            performance_source="fotmob",
            performance_details=PerformanceDetails(
                shooting=ShootingDetails(goals=goals, xg=xg, xgot=xg, non_penalty_xg=xg, shots=shots, shots_on_target=max(0, shots // 2)),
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
    zero_fw = RawPlayerStats(name="Bank Stürmer", team="Bayer 04 Leverkusen", team_short="B04", position="FWD", games=0, minutes=0, performance_source="fotmob")

    scored = engine.score_players([star_fw, avg_fw, weak_fw, cameo_fw, zero_fw], schedule, context, {}, None)
    by_name = {p.name: p for p in scored}

    assert by_name["Star Stürmer"].performance.index_score > by_name["Solider Stürmer"].performance.index_score
    assert by_name["Solider Stürmer"].performance.index_score > by_name["Schwacher Stürmer"].performance.index_score
    # Physical removed completely & FW weights sum to 100
    assert not hasattr(by_name["Star Stürmer"].performance.category_scores, "physical")
    assert sum(by_name["Star Stürmer"].performance.category_weights.model_dump().values()) == 100
    assert by_name["Star Stürmer"].performance.category_weights.shooting == 45
    # < 180 min cameo must not outscore full-season star
    assert by_name["Joker Stürmer"].performance.index_score < by_name["Star Stürmer"].performance.index_score
    # 0-minute player -> index 0 and all category_scores None
    assert by_name["Bank Stürmer"].performance.index_score == 0
    assert by_name["Bank Stürmer"].performance.category_scores.shooting is None
    assert by_name["Bank Stürmer"].performance.category_weights == CategoryWeights()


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

    rec = RawPlayerStats(name="Test Spieler", team="FC Bayern München", team_short="FCB", position="MID")
    ok = parse_fotmob_player_page_data(sample_page_data, rec)
    assert ok is True
    assert rec.performance_source == "fotmob"
    assert rec.minutes == 990
    assert rec.games == 12
    assert rec.starts == 11
    assert rec.performance_details.shooting.xgot == 4.8
    assert rec.performance_details.shooting.headed_shots is None  # Honestly omitted!
    assert not hasattr(rec.performance_details, "physical")
    assert rec.performance_details.passing.line_breaking_passes == 67
    assert rec.performance_details.passing.successful_crosses == 12
    assert rec.performance_details.passing.successful_crosses_pct == 33.3
    assert rec.performance_details.discipline.yellow_cards == 2
    assert rec.performance_details.discipline.red_cards == 0


def test_rest_bonus_and_warning_press_affect_buy_score() -> None:
    engine = ScoringEngine()
    schedule = _make_base_schedule()
    ref_date = date(2026, 12, 22)

    rested = RawPlayerStats(
        name="Florian Wirtz",
        team="Bayer 04 Leverkusen",
        team_short="B04",
        position="MID",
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
