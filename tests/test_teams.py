"""Unit tests for `teams` briefings: Pydantic validation, last competitive match selection, and deduplication."""

from __future__ import annotations

from datetime import date

import pytest
from pydantic import ValidationError

from src.collectors.context_collector import ContextBundle, ManualOverrides
from src.collectors.schedule_collector import select_last_competitive_match
from src.models import (
    InjuryEntry,
    PlayersDataset,
    RawPlayerStats,
    ScheduleBundle,
    TeamFixture,
    TeamInfo,
    TeamLastMatch,
    TeamStanding,
    TeamUnavailablePlayer,
)
from src.processors.team_briefings import build_teams_briefings, deduplicate_unavailable_players
from tests.test_models import _valid_v2_payload


def test_team_info_pydantic_validation_and_strict_rejection() -> None:
    payload = _valid_v2_payload()
    payload["teams"] = {
        "FC Bayern München": {
            "team": "FC Bayern München",
            "team_short": "FCB",
            "last_match": {
                "date": "2026-12-18",
                "competition": "Bundesliga",
                "opponent": "SV Werder Bremen",
                "is_home": True,
                "result": "2:0",
            },
            "unavailable_players": [
                {
                    "name": "Manuel Neuer",
                    "position": "GK",
                    "type": "INJURED",
                    "reason": "Fußverletzung",
                    "expected_return": "Anfang Januar 2027",
                },
                {
                    "name": "Joshua Kimmich",
                    "position": "MID",
                    "type": "SUSPENDED",
                    "reason": "Gelbsperre (5. Gelbe)",
                    "expected_return": None,
                },
            ],
        }
    }

    dataset = PlayersDataset.model_validate(payload)
    assert "FC Bayern München" in dataset.teams
    fcb = dataset.teams["FC Bayern München"]
    assert fcb.last_match is not None
    assert fcb.last_match.result == "2:0"
    assert len(fcb.unavailable_players) == 2

    # Invalid unavailable type must be rejected
    bad = _valid_v2_payload()
    bad["teams"] = {
        "FC Bayern München": {
            "team": "FC Bayern München",
            "team_short": "FCB",
            "last_match": None,
            "unavailable_players": [
                {
                    "name": "Test",
                    "position": "FWD",
                    "type": "DOUBTFUL",
                    "reason": "Angeschlagen",
                    "expected_return": None,
                }
            ],
        }
    }
    with pytest.raises(ValidationError):
        PlayersDataset.model_validate(bad)

    # Invalid date format on last_match must be rejected
    with pytest.raises(ValidationError):
        TeamLastMatch(
            date="18.12.2026",
            competition="Bundesliga",
            opponent="RB Leipzig",
            is_home=True,
            result="2:1",
        )


def test_select_last_competitive_match_excludes_friendlies_and_unfinished() -> None:
    today = date(2026, 12, 23)
    fixtures = [
        TeamFixture(
            date="2026-12-12",
            datetime_utc="2026-12-12T14:30:00Z",
            competition="Bundesliga",
            team_short="FCB",
            opponent="FC Augsburg",
            opponent_short="FCA",
            is_home=False,
            is_finished=True,
            goals_for=3,
            goals_against=1,
            source="openligadb",
        ),
        TeamFixture(
            date="2026-12-18",
            datetime_utc="2026-12-18T19:30:00Z",
            competition="DFB-Pokal",
            team_short="FCB",
            opponent="RB Leipzig",
            opponent_short="RBL",
            is_home=True,
            is_finished=True,
            goals_for=2,
            goals_against=1,
            source="openligadb",
        ),
        TeamFixture(
            date="2026-12-21",
            datetime_utc="2026-12-21T16:00:00Z",
            competition="Club Friendlies",
            team_short="FCB",
            opponent="Ajax",
            opponent_short="AJA",
            is_home=True,
            is_finished=True,
            goals_for=4,
            goals_against=0,
            source="espn",
        ),
        TeamFixture(
            date="2026-12-28",
            datetime_utc="2026-12-28T19:30:00Z",
            competition="Bundesliga",
            team_short="FCB",
            opponent="Borussia Dortmund",
            opponent_short="BVB",
            is_home=True,
            is_finished=False,
            source="openligadb",
        ),
    ]

    last = select_last_competitive_match(fixtures, today=today)
    assert last is not None
    assert last.competition == "DFB-Pokal"
    assert last.date == "2026-12-18"
    assert last.result_str == "2:1"


def test_deduplicate_unavailable_players_merges_and_sorts_suspended_first() -> None:
    entries = [
        InjuryEntry(
            name="Niklas Süle",
            team_short="BVB",
            position=None,
            status="Verletzt",
            expected_return="Unbekannt",
            source="fotmob",
            unavailable_type="INJURED",
        ),
        InjuryEntry(
            name="Niklas Suele",
            team_short="BVB",
            position="DEF",
            status="Verletzt (Syndesmose)",
            expected_return="Februar",
            source="rss",
            unavailable_type="INJURED",
        ),
        InjuryEntry(
            name="Emre Can",
            team_short="BVB",
            position="MID",
            status="Verletzt",
            expected_return="Unbekannt",
            source="fotmob",
            unavailable_type="INJURED",
        ),
        InjuryEntry(
            name="Emre Can",
            team_short="BVB",
            position="MID",
            status="Gelbsperre (5. Gelbe)",
            expected_return="Nächster Spieltag",
            source="rss",
            unavailable_type="SUSPENDED",
        ),
        InjuryEntry(
            name="Waldemar Anton",
            team_short="BVB",
            position=None,
            status="Verletzt (Adduktoren)",
            expected_return="Mitte Januar",
            source="manual",
            unavailable_type="INJURED",
        ),
    ]

    result = deduplicate_unavailable_players(
        entries,
        position_by_norm_name={"waldemar anton": "DEF", "niklas suele": "DEF"},
    )

    assert len(result) == 3
    # 1. SUSPENDED comes before INJURED
    assert result[0].name == "Emre Can"
    assert result[0].type == "SUSPENDED"
    assert result[0].reason == "Gelbsperre (5. Gelbe)"
    # 2. INJURED sorted alphabetically: Niklas Süle before Waldemar Anton
    assert result[1].type == "INJURED"
    assert result[1].name == "Niklas Süle"
    assert result[1].position == "DEF"
    assert result[1].reason == "Syndesmose"
    assert result[1].expected_return == "Februar"

    assert result[2].type == "INJURED"
    assert result[2].name == "Waldemar Anton"
    assert result[2].position == "DEF"
    assert result[2].reason == "Adduktoren"


def test_build_teams_briefings_uses_official_club_names_and_empty_lists() -> None:
    schedule = ScheduleBundle(
        season=2026,
        current_matchday=15,
        standings={
            "FCB": TeamStanding("FC Bayern München", "FCB", 14, 34, 40, 12, 28, 1, 5.2),
            "SCF": TeamStanding("SC Freiburg", "SCF", 14, 24, 21, 16, 5, 6, 3.4),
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
            )
        },
    )
    context = ContextBundle(
        overrides=ManualOverrides(),
        unavailable_by_team={
            "FCB": [
                InjuryEntry(
                    name="Manuel Neuer",
                    team_short="FCB",
                    position="GK",
                    status="Fußverletzung",
                    expected_return="Anfang Januar 2027",
                    unavailable_type="INJURED",
                )
            ]
        },
    )
    raw_players = [
        RawPlayerStats(name="Manuel Neuer", team="FC Bayern München", team_short="FCB", position="GK")
    ]

    teams = build_teams_briefings(schedule, context, raw_players)
    assert set(teams.keys()) == {"FC Bayern München", "SC Freiburg"}
    assert isinstance(teams["FC Bayern München"], TeamInfo)
    assert teams["FC Bayern München"].last_match is not None
    assert teams["FC Bayern München"].last_match.result == "2:0"
    assert len(teams["FC Bayern München"].unavailable_players) == 1
    assert teams["SC Freiburg"].last_match is None
    assert teams["SC Freiburg"].unavailable_players == []
