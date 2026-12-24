"""Unit tests for German translations, own-absence & Predicted XI scoring, FotMob previews, and PressAnalyzer."""

from __future__ import annotations

import json
from datetime import date

from src.collectors.context_collector import ContextBundle, ContextCollector, ManualOverrides
from src.collectors.fotmob_collector import parse_fotmob_match_preview_lineup, parse_fotmob_player_page_data
from src.collectors.press_collector import detect_mentioned_clubs, group_articles_by_team
from src.models import (
    DefendingDetails,
    DisciplineDetails,
    InjuryEntry,
    NewsArticle,
    PassingDetails,
    PerformanceDetails,
    PlayerAppearance,
    PossessionDetails,
    RawPlayerStats,
    ScheduleBundle,
    ShootingDetails,
    TeamFixture,
    TeamInfo,
    TeamStanding,
    TeamUnavailablePlayer,
)
from src.processors.injury_prognosis import is_return_date_expired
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
        position="MID",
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
                    position="MID",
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
                    position="MID",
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
    p_start = RawPlayerStats(name="Harry Kane", team="FC Bayern München", team_short="FCB", position="FWD", fotmob_id=101)
    p_bench = RawPlayerStats(name="Thomas Müller", team="FC Bayern München", team_short="FCB", position="MID", fotmob_id=102)
    p_susp = RawPlayerStats(name="Angelo Stiller", team="VfB Stuttgart", team_short="VFB", position="MID", fotmob_id=201)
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

    susp_c, start_c, bench_c = parse_fotmob_match_preview_lineup(
        preview_props, by_id, by_key, ref_date=date(2026, 12, 23)
    )
    assert (susp_c, start_c, bench_c) == (1, 1, 1)
    assert p_start.predicted_xi_status == "STARTER"
    assert p_bench.predicted_xi_status == "BENCH"
    assert p_susp.suspension_status == "Gesperrt"
    assert p_inj.injury_status == "Oberschenkelverletzung"
    assert p_inj.injury_return == "Anfang Januar 2027"


def test_press_analyzer_club_fallback_and_ambiguous_word_guard() -> None:
    players = [
        RawPlayerStats(name="Florian Wirtz", team="Bayer 04 Leverkusen", team_short="B04", position="MID"),
        RawPlayerStats(name="Harry Kane", team="FC Bayern München", team_short="FCB", position="FWD"),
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
        RawPlayerStats(name="Jamal Musiala", team="FC Bayern München", team_short="FCB", position="MID"),
        RawPlayerStats(name="Serge Gnabry", team="FC Bayern München", team_short="FCB", position="MID"),
        RawPlayerStats(name="Joshua Kimmich", team="FC Bayern München", team_short="FCB", position="MID"),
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
    ctx = ContextCollector().collect(
        players=club_players,
        articles=[],
        extra_absences=absences,
        ref_date=date(2026, 12, 23),
    )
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


def test_stale_injury_self_healing_last_match_crosscheck_and_rss_guards() -> None:
    ref = date(2026, 12, 24)
    schedule = ScheduleBundle(
        season=2026,
        current_matchday=15,
        standings={
            "FCB": TeamStanding("FC Bayern München", "FCB", 14, 34, 40, 12, 28, 1, 5.4),
            "B04": TeamStanding("Bayer 04 Leverkusen", "B04", 14, 31, 32, 15, 17, 2, 5.1),
        },
        last_match_by_team={
            "FCB": TeamFixture(
                date="2026-12-18",
                datetime_utc="2026-12-18T19:30:00Z",
                competition="Bundesliga",
                team_short="FCB",
                opponent="SV Werder Bremen",
                opponent_short="SVW",
                is_home=True,
                is_finished=True,
                goals_for=2,
                goals_against=0,
            ),
            "B04": TeamFixture(
                date="2026-12-19",
                datetime_utc="2026-12-19T14:30:00Z",
                competition="Bundesliga",
                team_short="B04",
                opponent="FC Augsburg",
                opponent_short="FCA",
                is_home=True,
                is_finished=True,
                goals_for=4,
                goals_against=1,
            ),
        },
    )

    # 1. Michael Olise: falsely flagged INJURED on FotMob/old source, BUT played 90 min on 2026-12-18 -> MUST reset to FIT!
    olise = RawPlayerStats(
        name="Michael Olise",
        team="FC Bayern München",
        team_short="FCB",
        position="MID",
        games=14,
        starts=13,
        minutes=1120,
        injury_status="Oberschenkelverletzung",
        injury_return="Mehrere Wochen",
        recent_appearances=[PlayerAppearance("2026-12-18", "Bundesliga", "SV Werder Bremen", 90, True)],
    )
    # 2. Alphonso Davies: played on 2026-12-18, mentioned ONLY in past-tense 2026-12-21 RSS -> MUST stay FIT!
    davies = RawPlayerStats(
        name="Alphonso Davies",
        team="FC Bayern München",
        team_short="FCB",
        position="DEF",
        games=12,
        starts=12,
        minutes=1040,
        recent_appearances=[PlayerAppearance("2026-12-18", "Bundesliga", "SV Werder Bremen", 90, True)],
    )
    # 3. Joshua Kimmich: played on 2026-12-18, picked up 5th yellow (SUSPENDED) -> MUST STAY SUSPENDED!
    kimmich = RawPlayerStats(
        name="Joshua Kimmich",
        team="FC Bayern München",
        team_short="FCB",
        position="MID",
        games=14,
        starts=14,
        minutes=1260,
        suspension_status="Gelbsperre (5. Gelbe)",
        recent_appearances=[PlayerAppearance("2026-12-18", "Bundesliga", "SV Werder Bremen", 90, True)],
    )
    # 4. Nathan Tella: scored in B04 4:1 match report that also mentions another player's injury -> MUST stay FIT!
    tella = RawPlayerStats(
        name="Nathan Tella",
        team="Bayer 04 Leverkusen",
        team_short="B04",
        position="FWD",
        games=11,
        starts=8,
        minutes=740,
        recent_appearances=[PlayerAppearance("2026-12-19", "Bundesliga", "FC Augsburg", 90, True)],
    )
    # 5. Exequiel Palacios: played 65 min on 2026-12-19, THEN fresh post-match article on 2026-12-21 confirms new injury -> KEPT INJURED!
    palacios = RawPlayerStats(
        name="Exequiel Palacios",
        team="Bayer 04 Leverkusen",
        team_short="B04",
        position="MID",
        games=10,
        starts=9,
        minutes=810,
        recent_appearances=[PlayerAppearance("2026-12-19", "Bundesliga", "FC Augsburg", 65, True)],
    )
    # 6. Stale expired expected_return (> 7 days past: "Ende November 2026" on Dec 24) -> PRUNED!
    expired_p = RawPlayerStats(
        name="Sacha Boey",
        team="FC Bayern München",
        team_short="FCB",
        position="DEF",
        injury_status="Knieverletzung",
        injury_return="Ende November 2026",
    )

    articles = [
        # Past-tense retrospective sentence (must NOT flag Olise or Davies!)
        NewsArticle(
            date="2026-12-21",
            source="90min",
            title="Bayern-Hinrundenfazit",
            summary="Zudem wurden auch schon Michael Olise und Alphonso Davies bereits von Verletzungen ausgebremst.",
            team_short_hint="FCB",
        ),
        # Match report mentioning injury in sentence 1 and Tella scoring in sentence 2 (must NOT flag Tella!)
        NewsArticle(
            date="2026-12-22",
            source="90min",
            title="Leverkusen souverän",
            summary="Jonas Hofmann fehlte wegen einer Muskelverletzung. Nathan Tella schraubte das Ergebnis in der Nachspielzeit auf 4:1.",
            team_short_hint="B04",
        ),
        # Fresh post-match injury strictly AFTER 2026-12-19 match (MUST flag Palacios!)
        NewsArticle(
            date="2026-12-21",
            source="Kicker",
            title="Bittere Diagnose für Leverkusen",
            summary="Exequiel Palacios erlitt im Training einen Muskelfaserriss und fällt mehrere Wochen aus.",
            team_short_hint="B04",
        ),
        # Old RSS article (> 5 days old: 2026-12-15 -> 9 days before Dec 24) -> MUST be ignored!
        NewsArticle(
            date="2026-12-15",
            source="Kicker",
            title="Trainingspause in Leverkusen",
            summary="Nathan Tella fällt mit muskulären Problemen aus.",
            team_short_hint="B04",
        ),
    ]

    old_gemini_absence = InjuryEntry(
        name="Alphonso Davies",
        team_short="FCB",
        position="DEF",
        status="Muskelverletzung",
        expected_return="Unbekannt",
        source="gemini-pk",
        unavailable_type="INJURED",
        reported_date="2026-12-16",  # > 5 days old, not FotMob confirmed -> ignored!
    )

    players = [olise, davies, kimmich, tella, palacios, expired_p]
    ctx = ContextCollector().collect(
        players=players,
        articles=articles,
        extra_absences=[old_gemini_absence],
        schedule=schedule,
        ref_date=ref,
    )
    teams = build_teams_briefings(schedule=schedule, context=ctx, raw_players=players)

    fcb_unavail_names = {u.name for u in teams["FC Bayern München"].unavailable_players}
    b04_unavail_names = {u.name for u in teams["Bayer 04 Leverkusen"].unavailable_players}

    # Olise, Davies, Boey (expired), and Tella are all cleaned -> FIT!
    assert "Michael Olise" not in fcb_unavail_names
    assert "Alphonso Davies" not in fcb_unavail_names
    assert "Sacha Boey" not in fcb_unavail_names
    assert "Nathan Tella" not in b04_unavail_names

    # Kimmich (SUSPENDED) and Palacios (fresh post-match injury) remain unavailable!
    assert "Joshua Kimmich" in fcb_unavail_names
    assert "Exequiel Palacios" in b04_unavail_names

    # ScoringEngine confirms Michael Olise is FIT with YES for next match
    scored = ScoringEngine().score_players(players, schedule, ctx, {}, now_utc=None, teams=teams)
    olise_scored = next(p for p in scored if p.name == "Michael Olise")
    assert olise_scored.health.status == "FIT"
    assert olise_scored.health.fit_for_next_bl_match == "YES"
    assert len(ctx.discarded_stale_injuries) >= 3

    # Verify expired return date helper and FotMob historical guard
    assert is_return_date_expired("Ende November 2026", ref, grace_days=7) is True
    assert is_return_date_expired("Anfang Januar 2027", ref, grace_days=7) is False

    hist_rec = RawPlayerStats(name="Test Hist", team="FC Bayern München", team_short="FCB", position="DEF")
    parse_fotmob_player_page_data(
        {
            "injuryInformation": {
                "name": "Knee injury",
                "isHistorical": True,
                "expectedReturn": {"expectedReturnFallback": "Late November 2026"},
            },
            "mainLeague": {"leagueId": 54},
        },
        hist_rec,
        ref_date=ref,
    )
    assert hist_rec.injury_status is None
