"""Unit tests for strict Pydantic v2 validation of `players_data.json`."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from src.models import PlayersDataset


def _valid_sample_payload() -> dict:
    return {
        "meta": {
            "generated_at": "2026-12-22T08:00:00Z",
            "matchday": 15,
            "schema_version": "1.0",
        },
        "players": [
            {
                "kickbase_id": "",
                "name": "Florian Wirtz",
                "short_name": "F. Wirtz",
                "team": "Bayer 04 Leverkusen",
                "team_short": "B04",
                "position": "MF",
                "recommendation": {
                    "buy_score": 84,
                    "verdict": "BUY",
                    "startelf_probability": 90,
                    "summary_reason": "Im Pokal geschont, starker Performance-Trend, machbarer nächster Gegner.",
                },
                "workload": {
                    "risk_level": "LOW",
                    "rest_bonus": True,
                    "minutes_last_7_days": 90,
                    "minutes_last_14_days": 180,
                    "rest_days_until_next_bl": 5,
                    "recent_matches": [
                        {
                            "date": "2026-12-16",
                            "competition": "DFB-Pokal",
                            "opponent": "VfB Stuttgart",
                            "minutes_played": 0,
                            "started": False,
                        }
                    ],
                    "upcoming_other_competitions": [
                        {
                            "date": "2026-12-29",
                            "competition": "Champions League",
                            "opponent": "Inter Mailand",
                            "is_home": False,
                        }
                    ],
                },
                "performance": {
                    "index_score": 88,
                    "avg_points_last_5": 162,
                    "avg_raw_points_last_5": 98,
                    "points_per_million": 3.4,
                    "goals_actual": 6,
                    "xg": 5.1,
                    "assists_actual": 7,
                    "xa": 6.4,
                    "luck_status": "FAIR",
                    "key_metrics": {
                        "pass_accuracy_pct": 87.5,
                        "duels_won_pct": 54.2,
                        "shots_per_90": 3.1,
                        "key_passes_per_90": 3.4,
                        "set_piece_taker": True,
                    },
                },
                "press": [
                    {
                        "date": "2026-12-20",
                        "source": "Kicker",
                        "sentiment": "POSITIVE",
                        "bullet": "Trainer lobt Frische nach der Pause unter der Woche.",
                    }
                ],
                "context": {
                    "yellow_cards": 4,
                    "suspension_risk": True,
                    "injured_competitors": [
                        {
                            "name": "Jonas Hofmann",
                            "status": "Verletzt",
                            "expected_return": "Unbekannt",
                        }
                    ],
                    "upcoming_bundesliga": [
                        {
                            "matchday": 16,
                            "opponent": "1. FC Heidenheim",
                            "is_home": True,
                            "difficulty": 2,
                        }
                    ],
                },
            }
        ],
    }


def test_valid_dataset_passes_strict_validation() -> None:
    dataset = PlayersDataset.model_validate(_valid_sample_payload())
    assert dataset.meta.schema_version == "1.0"
    assert len(dataset.players) == 1
    assert dataset.players[0].kickbase_id == ""
    assert dataset.players[0].position == "MF"


def test_invalid_enums_and_ranges_are_rejected() -> None:
    bad_pos = _valid_sample_payload()
    bad_pos["players"][0]["position"] = "STRIKER"
    with pytest.raises(ValidationError):
        PlayersDataset.model_validate(bad_pos)

    bad_verdict = _valid_sample_payload()
    bad_verdict["players"][0]["recommendation"]["verdict"] = "HOLD"
    with pytest.raises(ValidationError):
        PlayersDataset.model_validate(bad_verdict)

    bad_score = _valid_sample_payload()
    bad_score["players"][0]["recommendation"]["buy_score"] = 105
    with pytest.raises(ValidationError):
        PlayersDataset.model_validate(bad_score)

    bad_nan = _valid_sample_payload()
    bad_nan["players"][0]["performance"]["xg"] = math.nan
    with pytest.raises(ValidationError):
        PlayersDataset.model_validate(bad_nan)

    bad_extra = _valid_sample_payload()
    bad_extra["players"][0]["unexpected_field"] = 123
    with pytest.raises(ValidationError):
        PlayersDataset.model_validate(bad_extra)
