"""Unit tests for German translations, own-absence & Predicted XI scoring, FotMob previews, and PressAnalyzer."""

from __future__ import annotations

import json
from datetime import date

from src.collectors.context_collector import ContextBundle, ContextCollector, ManualOverrides
from src.collectors.fotmob_collector import parse_fotmob_match_preview_lineup
from src.collectors.press_collector import detect_mentioned_clubs, group_articles_by_team
from src.models import (
    DefendingDetails,
    DisciplineDetails,
    NewsArticle,
    PassingDetails,
    PerformanceDetails,
    PlayerAppearance,
    PossessionDetails,
    RawPlayerStats,
    ShootingDetails,
    TeamInfo,
    TeamUnavailablePlayer,
)
from src.processors.press_analyzer import PressAnalyzer, parse_gemini_club_response
from src.processors.scoring_engine import ScoringEngine
from src.processors.team_briefings import build_teams_briefings
from src.utils.matching import player_match_key
from src.utils.translations import translate_absence_reason, translate_expected_return
from tests.test_scoring_engine import _make_base_schedule


def test_translations_injuries_suspensions_and_returns() -> None:
    # Injuries
    assert translate_absence_reason("Muscle injury") == "Muskelverletzung"
    assert translate_absence_reason("Thigh injury") == "Oberschenkelverletzung"
    assert translate_absence_reason("Hamstring injury") == "Oberschenkelverletzung"
    assert translate_absence_reason("Knee injury") == "Knieverletzung"
    assert translate_absence_reason("Ankle injury") == "Sprunggelenksverletzung"
    assert translate_absence_reason("Calf injury") == "Wadenverletzung"
    assert translate_absence_reason("Back injury") == "Rückenverletzung"
    assert translate_absence_reason("Shoulder injury") == "Schulterverletzung"
    assert translate_absence_reason("Groin injury") == "Leistenverletzung"
    assert translate_absence_reason("Foot injury") == "Fußverletzung"
    assert translate_absence_reason("Illness") == "Krankheit"
    assert translate_absence_reason("Concussion") == "Gehirnerschütterung"
    assert translate_absence_reason("ACL injury") == "Kreuzbandriss"
    assert translate_absence_reason("Cruciate ligament") == "Kreuzbandriss"
    assert translate_absence_reason("Broken ankle") == "Knöchelbruch"
    assert translate_absence_reason("Broken collarbone") == "Schlüsselbeinbruch"
    assert translate_absence_reason("Broken finger") == "Bruch"
    assert translate_absence_reason("Doubtful") == "Fraglich"
    assert translate_absence_reason("Knock") == "Angeschlagen"

    # Suspensions
    assert translate_absence_reason("Suspended") == "Gesperrt"
    assert translate_absence_reason("Yellow card suspension") == "Gelbsperre"
    assert translate_absence_reason("Accumulated yellows") == "Gelbsperre"
    assert translate_absence_reason("Red card suspension") == "Rotsperre"
    assert translate_absence_reason("Indirect card suspension") == "Gelb-Rot-Sperre"

    # Return dates (including all 12 months)
    assert translate_expected_return("Early January 2027") == "Anfang Januar 2027"
    assert translate_expected_return("Mid February 2027") == "Mitte Februar 2027"
    assert translate_expected_return("Late March 2027") == "Ende März 2027"
    assert translate_expected_return("Early May 2027") == "Anfang Mai 2027"
    assert translate_expected_return("Mid October 2027") == "Mitte Oktober 2027"
    assert translate_expected_return("Late December 2026") == "Ende Dezember 2026"
    assert translate_expected_return("Unknown") == "Unbekannt"
    assert translate_expected_return("Unknown", none_if_unknown=True) is None
    assert translate_expected_return("A few days") == "Wenige Tage"
    assert translate_expected_return("A few weeks") == "Wenige Wochen"
    assert translate_expected_return("Next match") == "Nächstes Spiel"


def _make_strong_starter(name: str = "Florian Wirtz", predicted_xi: str = "UNKNOWN") -> RawPlayerStats:
    return RawPlayerStats(
        name=name,
        team="Bayer 04 Leverkusen",
        team_short="B04",
        position="MF",
        games=14,
        starts=11,
        minutes=1050,
        goals=6,
        assists=7,
        xg=5.5,
        xa=6.2,
        predicted_xi_status=predicted_xi,  # type: ignore[arg-type]
        performance_source="fotmob",
        performance_details=PerformanceDetails(
            shooting=ShootingDetails(goals=6, xg=5.5, xgot=5.8, non_penalty_xg=5.5, shots=38, shots_on_target=18),
            passing=PassingDetails(assists=7, xa=6.2, successful_passes=640, successful_passes_pct=87.0, line_breaking_passes=105, chances_created=40),
            possession=PossessionDetails(successful_dribbles=30, successful_dribbles_pct=55.0, duels_won=70, duels_won_pct=53.0, touches=980),
            defending=DefendingDetails(defensive_contributions=25, tackles=14, interceptions=8, recoveries=48),
            discipline=DisciplineDetails(yellow_cards=2, red_cards=0),
        ),
        recent_appearances=[
            PlayerAppearance("2026-12-15", "Bundesliga", "FC Augsburg", 90, True),
            PlayerAppearance("2026-12-08", "Bundesliga", "SC Freiburg", 88, True),
            PlayerAppearance("2026-12-01", "Bundesliga", "SV Werder Bremen", 22, False),
        ],
    )


def test_scoring_own_absence_suspended_and_injured_overrides_recommendation() -> None:
    engine = ScoringEngine()
    schedule = _make_base_schedule()
    context = ContextBundle(overrides=ManualOverrides())
    ref_date = date(2026, 12, 22)

    player = _make_strong_starter("Florian Wirtz", predicted_xi="STARTER")

    # 1. Suspended -> startelf 0, buy_score <= 30, AVOID, German reason at start
    teams_susp = {
        "Bayer 04 Leverkusen": TeamInfo(
            team="Bayer 04 Leverkusen",
            team_short="B04",
            unavailable_players=[
                TeamUnavailablePlayer(
                    name="Florian Wirtz",
                    position="MF",
                    type="SUSPENDED",
                    reason="Gelbsperre",
                    expected_return="Nächstes Spiel",
                )
            ],
        )
    }
    rec_susp = engine.score_single_player(player, schedule, context, [], ref_date, teams=teams_susp)
    assert rec_susp.recommendation.startelf_probability == 0
    assert rec_susp.recommendation.buy_score <= 30
    assert rec_susp.recommendation.verdict == "AVOID"
    assert rec_susp.recommendation.summary_reason.startswith("Fällt am kommenden Spieltag aus (Gelbsperre).")

    # 2. Injured -> startelf 0, buy_score <= 35, AVOID, German reason at start
    teams_inj = {
        "Bayer 04 Leverkusen": TeamInfo(
            team="Bayer 04 Leverkusen",
            team_short="B04",
            unavailable_players=[
                TeamUnavailablePlayer(
                    name="Florian Wirtz",
                    position="MF",
                    type="INJURED",
                    reason="Muskelverletzung",
                    expected_return="Mitte Januar 2027",
                )
            ],
        )
    }
    rec_inj = engine.score_single_player(player, schedule, context, [], ref_date, teams=teams_inj)
    assert rec_inj.recommendation.startelf_probability == 0
    assert rec_inj.recommendation.buy_score <= 35
    assert rec_inj.recommendation.verdict == "AVOID"
    assert rec_inj.recommendation.summary_reason.startswith("Aktuell verletzt (Muskelverletzung")


def test_scoring_predicted_xi_starter_and_bench_adjustments() -> None:
    engine = ScoringEngine()
    schedule = _make_base_schedule()
    context = ContextBundle(overrides=ManualOverrides())
    ref_date = date(2026, 12, 22)

    base_p = _make_strong_starter("Robert Andrich", predicted_xi="UNKNOWN")
    starter_p = _make_strong_starter("Robert Andrich", predicted_xi="STARTER")
    bench_p = _make_strong_starter("Robert Andrich", predicted_xi="BENCH")

    r_unknown = engine.score_single_player(base_p, schedule, context, [], ref_date)
    r_starter = engine.score_single_player(starter_p, schedule, context, [], ref_date)
    r_bench = engine.score_single_player(bench_p, schedule, context, [], ref_date)

    assert r_starter.recommendation.startelf_probability == min(
        98, r_unknown.recommendation.startelf_probability + 12
    )
    assert r_bench.recommendation.startelf_probability == max(
        5, r_unknown.recommendation.startelf_probability - 15
    )


def test_fotmob_match_preview_extracts_suspensions_and_predicted_xi() -> None:
    p_start = RawPlayerStats(name="Harry Kane", team="FC Bayern München", team_short="FCB", position="FW", fotmob_id=101)
    p_bench = RawPlayerStats(name="Thomas Müller", team="FC Bayern München", team_short="FCB", position="MF", fotmob_id=102)
    p_susp = RawPlayerStats(name="Angelo Stiller", team="VfB Stuttgart", team_short="VFB", position="MF", fotmob_id=201)
    p_inj = RawPlayerStats(name="Jeff Chabot", team="VfB Stuttgart", team_short="VFB", position="DEF", fotmob_id=202)

    by_id = {p.fotmob_id: p for p in (p_start, p_bench, p_susp, p_inj) if p.fotmob_id}
    by_key = {player_match_key(p.name, p.team_short): p for p in (p_start, p_bench, p_susp, p_inj)}

    preview_props = {
        "content": {
            "lineup": {
                "homeTeam": {
                    "name": "Bayern München",
                    "starters": [[{"id": 101, "name": "Harry Kane"}]],
                    "subs": [{"id": 102, "name": "Thomas Müller"}],
                    "unavailable": [],
                },
                "awayTeam": {
                    "name": "VfB Stuttgart",
                    "starters": [],
                    "subs": [],
                    "unavailable": [
                        {"id": 201, "name": "Angelo Stiller", "unavailability": {"type": "suspension"}},
                        {
                            "id": 202,
                            "name": "Jeff Chabot",
                            "unavailability": {"type": "injury", "reason": "Thigh injury", "expectedReturn": "Early January 2027"},
                        },
                    ],
                },
            }
        }
    }

    susp_c, start_c, bench_c = parse_fotmob_match_preview_lineup(preview_props, by_id, by_key)
    assert (susp_c, start_c, bench_c) == (1, 1, 1)
    assert p_start.predicted_xi_status == "STARTER"
    assert p_bench.predicted_xi_status == "BENCH"
    assert p_susp.suspension_status == "Gesperrt"
    assert p_inj.injury_status == "Oberschenkelverletzung"
    assert p_inj.injury_return == "Anfang Januar 2027"


def test_press_analyzer_club_fallback_and_ambiguous_word_guard() -> None:
    players = [
        RawPlayerStats(name="Florian Wirtz", team="Bayer 04 Leverkusen", team_short="B04", position="MF"),
        RawPlayerStats(name="Harry Kane", team="FC Bayern München", team_short="FCB", position="FW"),
        RawPlayerStats(name="Niklas Stark", team="SV Werder Bremen", team_short="SVW", position="DEF"),
    ]
    articles = [
        NewsArticle(
            date="2026-12-22",
            source="Kicker",
            title="Werkself-PK vor dem Spieltag",
            summary="Trainer lobt die Frische im Kader. Wirtz ist topfit und steht sicher in der Startelf. Gegen Heidenheim will Leverkusen offensiv starten.",
        ),
        NewsArticle(
            date="2026-12-21",
            source="Sportschau",
            title="Sorgen beim Rekordmeister",
            summary="Nach der intensiven Woche muss Kane im Training pausieren und ist muskulär angeschlagen.",
        ),
        NewsArticle(
            date="2026-12-21",
            source="Kicker",
            title="Werder gewinnt verdient",
            summary="Stark aufgespielt hat Bremen in der zweiten Hälfte und kurz vor Schluss getroffen.",
        ),
    ]

    assert "B04" in detect_mentioned_clubs("Werkself-PK vor dem Spieltag")
    bundled = group_articles_by_team(articles, players=players, active_team_shorts={"B04", "FCB", "SVW"})
    assert len(bundled["B04"]) == 1
    assert len(bundled["FCB"]) == 1

    result = PressAnalyzer(gemini_api_key="").analyze(players, articles, articles_by_team=bundled)
    wirtz_items = result.press_by_key.get(player_match_key("Florian Wirtz", "B04")) or []
    kane_items = result.press_by_key.get(player_match_key("Harry Kane", "FCB")) or []
    stark_items = result.press_by_key.get(player_match_key("Niklas Stark", "SVW")) or []

    assert len(wirtz_items) == 1
    assert wirtz_items[0].sentiment == "POSITIVE"
    assert "Wirtz" in wirtz_items[0].bullet

    assert len(kane_items) == 1
    assert kane_items[0].sentiment == "WARNING"
    assert "Kane" in kane_items[0].bullet

    # Common German word "Stark" at sentence start must NOT falsely attach to Niklas Stark
    assert stark_items == []


def test_parse_gemini_club_response_and_merge_absences_into_teams() -> None:
    club_players = [
        RawPlayerStats(name="Jamal Musiala", team="FC Bayern München", team_short="FCB", position="MF"),
        RawPlayerStats(name="Serge Gnabry", team="FC Bayern München", team_short="FCB", position="MF"),
        RawPlayerStats(name="Joshua Kimmich", team="FC Bayern München", team_short="FCB", position="MF"),
    ]
    mock_gemini_json = json.dumps(
        {
            "player_press": [
                {
                    "player_name": "Jamal Musiala",
                    "date": "2026-12-22",
                    "source": "Vereins-PK",
                    "sentiment": "POSITIVE",
                    "bullet": "Trainer bestätigt Top-Fitness und Startelf-Einsatz nach voller Trainingswoche.",
                }
            ],
            "detected_absences": [
                {
                    "player_name": "Serge Gnabry",
                    "type": "INJURED",
                    "reason": "Knee injury",
                    "expected_return": "Late January 2027",
                },
                {
                    "player_name": "Joshua Kimmich",
                    "type": "SUSPENDED",
                    "reason": "Yellow card suspension",
                    "expected_return": "Next match",
                },
            ],
        },
        ensure_ascii=False,
    )

    press_map, absences = parse_gemini_club_response(
        raw_json_text=mock_gemini_json,
        club_players=club_players,
        team_short="FCB",
        fallback_date="2026-12-22",
    )

    musiala_key = player_match_key("Jamal Musiala", "FCB")
    assert len(press_map[musiala_key]) == 1
    assert press_map[musiala_key][0].sentiment == "POSITIVE"
    assert len(absences) == 2

    # Merge detected_absences via ContextCollector -> populates both teams AND competitor context
    schedule = _make_base_schedule()
    ctx = ContextCollector().collect(players=club_players, articles=[], extra_absences=absences)
    teams = build_teams_briefings(schedule=schedule, context=ctx, raw_players=club_players)

    fcb_unavail = teams["FC Bayern München"].unavailable_players
    assert len(fcb_unavail) == 2
    assert fcb_unavail[0].name == "Joshua Kimmich"
    assert fcb_unavail[0].type == "SUSPENDED"
    assert fcb_unavail[0].reason == "Gelbsperre"
    assert fcb_unavail[0].expected_return == "Nächstes Spiel"

    assert fcb_unavail[1].name == "Serge Gnabry"
    assert fcb_unavail[1].type == "INJURED"
    assert fcb_unavail[1].reason == "Knieverletzung"
    assert fcb_unavail[1].expected_return == "Ende Januar 2027"

    # Musiala sees both midfield teammates in injured_competitors
    comp_names = {c.name for c in ctx.injured_competitors_by_player_key.get(musiala_key, [])}
    assert comp_names == {"Serge Gnabry", "Joshua Kimmich"}
