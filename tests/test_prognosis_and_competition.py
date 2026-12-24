"""Unit tests for injury_prognosis.py, PlayerAvailability rates, and positional competition_status."""

from __future__ import annotations

from datetime import date

from src.collectors.context_collector import ContextBundle, ManualOverrides
from src.models import PressItem, RawPlayerStats, TeamInfo, TeamUnavailablePlayer
from src.processors.injury_prognosis import (
    classify_fit_for_next_match,
    compute_player_health,
    estimate_days_from_injury_reason,
    estimate_days_from_return_text,
)
from src.processors.scoring_engine import (
    ScoringEngine,
    compute_competition_status,
    compute_player_availability,
)
from tests.test_scoring_engine import _make_base_schedule


def test_injury_duration_heuristics_cover_all_five_severity_tiers() -> None:
    # Tier 1: 3–5 days
    for reason in ("Angeschlagen", "Erkältung", "Krankheit", "Fraglich", "Belastungssteuerung"):
        days = estimate_days_from_injury_reason(reason)
        assert 3 <= days <= 5, f"{reason} -> {days}"

    # Tier 2: 7–14 days
    for reason in ("Prellung", "Zerrung", "Muskuläre Probleme", "Adduktorenverletzung"):
        days = estimate_days_from_injury_reason(reason)
        assert 7 <= days <= 14, f"{reason} -> {days}"

    # Tier 3: 18–28 days
    for reason in ("Muskelfaserriss", "Wadenverletzung", "Oberschenkelverletzung", "Gehirnerschütterung"):
        days = estimate_days_from_injury_reason(reason)
        assert 18 <= days <= 28, f"{reason} -> {days}"

    # Tier 4: 40–65 days
    for reason in ("Muskelbündelriss", "Außenbandriss", "Sprunggelenksverletzung", "Meniskusverletzung", "Schulterverletzung"):
        days = estimate_days_from_injury_reason(reason)
        assert 40 <= days <= 65, f"{reason} -> {days}"

    # Tier 5: 120–240 days
    for reason in ("Kreuzbandriss", "Achillessehnenriss", "Knöchelbruch", "Operation"):
        days = estimate_days_from_injury_reason(reason)
        assert 120 <= days <= 240, f"{reason} -> {days}"


def test_return_text_parsing_and_fit_for_next_bl_match_thresholds() -> None:
    ref = date(2026, 12, 24)
    # Winterpause: next BL matchday 15 on 2027-01-08 -> 15 days away
    days_to_next = 15

    # "Anfang Januar 2027" (~Jan 5 -> 12 days) vs 15 days to next BL -> 12 <= 15 - 2 (13) -> YES
    early_jan_days = estimate_days_from_return_text("Anfang Januar 2027", ref, days_to_next)
    assert early_jan_days == 12
    assert classify_fit_for_next_match(early_jan_days, days_to_next) == "YES"

    # "Mitte Januar 2027" (~Jan 15 -> 22 days) vs 15 days -> 22 > 19 -> NO
    mid_jan_days = estimate_days_from_return_text("Mitte Januar 2027", ref, days_to_next)
    assert mid_jan_days == 22
    assert classify_fit_for_next_match(mid_jan_days, days_to_next) == "NO"

    # Borderline "Ca. 2 Wochen" (14 days) vs 15 days -> 13 < 14 <= 19 -> MAYBE
    two_weeks = estimate_days_from_return_text("Ca. 2 Wochen", ref, days_to_next)
    assert two_weeks == 14
    assert classify_fit_for_next_match(two_weeks, days_to_next) == "MAYBE"

    # "Wenige Tage" -> 4 days -> YES for 15 days away, MAYBE for 4 days away
    few_days = estimate_days_from_return_text("Wenige Tage", ref, days_to_next)
    assert few_days == 4
    assert classify_fit_for_next_match(few_days, 15) == "YES"
    assert classify_fit_for_next_match(few_days, 4) == "MAYBE"

    # "Nächstes Spiel" -> always YES
    next_game = estimate_days_from_return_text("Nächstes Spiel", ref, 5)
    assert next_game == 3
    assert classify_fit_for_next_match(next_game, 5) == "YES"


def test_compute_player_health_fit_suspended_injured_and_doubtful() -> None:
    ref = date(2026, 12, 24)
    next_bl = date(2027, 1, 8)  # 15 days away (ST 15)

    # 1. Fit
    fit = compute_player_health(None, ref_date=ref, next_bl_date=next_bl, next_bl_matchday=15)
    assert fit.status == "FIT"
    assert fit.reason is None
    assert fit.estimated_days_out == 0
    assert fit.fit_for_next_bl_match == "YES"
    assert "ST 15" in fit.prognosis_note

    # 2. Suspended -> always NO
    susp = compute_player_health(
        TeamUnavailablePlayer(
            name="Angelo Stiller",
            position="MF",
            type="SUSPENDED",
            reason="Gelb-Rot-Sperre",
            expected_return="Nächstes Spiel",
        ),
        ref_date=ref,
        next_bl_date=next_bl,
        next_bl_matchday=15,
    )
    assert susp.status == "SUSPENDED"
    assert susp.fit_for_next_bl_match == "NO"
    assert susp.reason == "Gelb-Rot-Sperre"

    # 3. Injured without expected_return -> uses heuristic (Muskelfaserriss ~21 days vs 15 -> NO)
    inj_no_ret = compute_player_health(
        TeamUnavailablePlayer(
            name="Test Spieler",
            position="FW",
            type="INJURED",
            reason="Muskelfaserriss",
            expected_return=None,
        ),
        ref_date=ref,
        next_bl_date=next_bl,
        next_bl_matchday=15,
    )
    assert inj_no_ret.status == "INJURED"
    assert inj_no_ret.estimated_days_out == 21
    assert inj_no_ret.fit_for_next_bl_match == "NO"
    assert "Muskelfaserriss" in inj_no_ret.prognosis_note

    # 4. Injured with early return before ST 15 ("Ende Dezember 2026" -> 2 days vs 15 -> YES!)
    inj_early = compute_player_health(
        TeamUnavailablePlayer(
            name="Mitchell Weiser",
            position="DEF",
            type="INJURED",
            reason="Muskelverletzung",
            expected_return="Ende Dezember 2026",
        ),
        ref_date=ref,
        next_bl_date=next_bl,
        next_bl_matchday=15,
    )
    assert inj_early.status == "INJURED"
    assert inj_early.estimated_days_out == 2
    assert inj_early.fit_for_next_bl_match == "YES"
    assert "voraussichtlich fit" in inj_early.prognosis_note.lower()

    # 5. Doubtful via warning press when next BL match is in 3 days
    doubtful = compute_player_health(
        None,
        ref_date=date(2026, 12, 24),
        next_bl_date=date(2026, 12, 27),
        next_bl_matchday=15,
        recent_press=[
            PressItem(
                date="2026-12-23",
                source="Kicker",
                sentiment="WARNING",
                bullet="Einsatz am Wochenende wegen Trainingspause fraglich.",
            )
        ],
    )
    assert doubtful.status == "DOUBTFUL"
    assert doubtful.fit_for_next_bl_match == "MAYBE"


def test_player_availability_calculations() -> None:
    avail = compute_player_availability(starts_season=11, team_matches_season=14, minutes_played_season=990)
    assert avail.starts_season == 11
    assert avail.team_matches_season == 14
    assert avail.minutes_played_season == 990
    assert avail.start_rate_pct == 78.6
    assert avail.minutes_rate_pct == 78.6

    # Never exceeds 100% even with edge-case extra minutes
    full = compute_player_availability(starts_season=14, team_matches_season=14, minutes_played_season=1280)
    assert full.start_rate_pct == 100.0
    assert full.minutes_rate_pct == 100.0


def test_competition_status_all_four_levels_and_surname_extraction() -> None:
    def _p(name: str, pos: str, mins: int, games: int = 10) -> RawPlayerStats:
        return RawPlayerStats(
            name=name,
            team="FC Bayern München",
            team_short="FCB",
            position=pos,  # type: ignore[arg-type]
            games=games,
            minutes=mins,
        )

    squad = [
        # GK: 1 starter + 1 backup (0 min -> not counted as relevant competitor) => LOW_COMPETITION
        _p("Manuel Neuer", "GK", 1170, 13),
        _p("Daniel Peretz", "GK", 0, 0),
        # FW: 3 active players => 2 competitors => NORMAL
        _p("Harry Kane", "FW", 1150, 14),
        _p("Serge Gnabry", "FW", 680, 11),
        _p("Mathys Tel", "FW", 320, 8),
        # DEF: 5 active players => 4 competitors => HIGH_COMPETITION
        _p("Dayot Upamecano", "DEF", 1200, 14),
        _p("Min-Jae Kim", "DEF", 1180, 14),
        _p("Alphonso Davies", "DEF", 1020, 12),
        _p("Raphaël Guerreiro", "DEF", 640, 10),
        _p("Josip Stanišić", "DEF", 360, 5),
        # MF: 2 active + 1 injured teammate (Matthijs de Ligt test for particles!) => COMPETITOR_INJURED
        _p("Joshua Kimmich", "MF", 1260, 14),
        _p("Leon Goretzka", "MF", 720, 10),
    ]

    # 1. LOW_COMPETITION (0 relevant GK competitors)
    gk_status = compute_competition_status(squad[0], squad, team_matches_season=14)
    assert gk_status.level == "LOW_COMPETITION"
    assert gk_status.total_competitors == 0
    assert gk_status.injured_count == 0
    assert gk_status.injured_names == []

    # 2. NORMAL (2 relevant FW competitors, none injured)
    fw_status = compute_competition_status(squad[2], squad, team_matches_season=14)
    assert fw_status.level == "NORMAL"
    assert fw_status.total_competitors == 2

    # 3. HIGH_COMPETITION (4 relevant DEF competitors, none injured)
    def_status = compute_competition_status(squad[5], squad, team_matches_season=14)
    assert def_status.level == "HIGH_COMPETITION"
    assert def_status.total_competitors == 4

    # 4. COMPETITOR_INJURED (overrides HIGH/NORMAL/LOW, lists clean surnames)
    unavail = [
        TeamUnavailablePlayer(name="Aleksandar Pavlović", position="MF", type="INJURED", reason="Knieverletzung"),
        TeamUnavailablePlayer(name="João Palhinha", position="MF", type="SUSPENDED", reason="Gelbsperre"),
        TeamUnavailablePlayer(name="Joshua Kimmich", position="MF", type="INJURED", reason="Angeschlagen"),  # self excluded!
    ]
    mf_status = compute_competition_status(squad[10], squad, unavailable_team_players=unavail, team_matches_season=14)
    assert mf_status.level == "COMPETITOR_INJURED"
    assert mf_status.injured_count == 2
    assert mf_status.injured_names == ["Palhinha", "Pavlović"]


def test_scoring_engine_populates_availability_health_and_competition_status() -> None:
    engine = ScoringEngine()
    schedule = _make_base_schedule()
    context = ContextBundle(overrides=ManualOverrides())
    ref = date(2026, 12, 22)

    p1 = RawPlayerStats(name="Florian Wirtz", team="Bayer 04 Leverkusen", team_short="B04", position="MF", games=14, starts=13, minutes=1170)
    p2 = RawPlayerStats(name="Granit Xhaka", team="Bayer 04 Leverkusen", team_short="B04", position="MF", games=14, starts=14, minutes=1260)
    teams = {
        "Bayer 04 Leverkusen": TeamInfo(
            team="Bayer 04 Leverkusen",
            team_short="B04",
            unavailable_players=[
                TeamUnavailablePlayer(name="Jonas Hofmann", position="MF", type="INJURED", reason="Muskelverletzung", expected_return="Mitte Januar 2027")
            ],
        )
    }

    scored = engine.score_players([p1, p2], schedule, context, {}, now_utc=None, teams=teams)
    wirtz = next(p for p in scored if p.name == "Florian Wirtz")
    assert wirtz.availability.starts_season == 13
    assert wirtz.availability.team_matches_season == 14
    assert wirtz.availability.start_rate_pct == 92.9
    assert wirtz.availability.minutes_rate_pct == 92.9
    assert wirtz.health.status == "FIT"
    assert wirtz.health.fit_for_next_bl_match == "YES"
    assert wirtz.context.competition_status.level == "COMPETITOR_INJURED"
    assert wirtz.context.competition_status.injured_count == 1
    assert wirtz.context.competition_status.injured_names == ["Hofmann"]
