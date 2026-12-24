"""Unit tests for strict Pydantic v2 validation of schema_version 2.0 (`players_data.json`)."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from src.models import PlayersDataset


def _valid_v2_payload() -> dict:
    return {
        "meta": {
            "generated_at": "2026-12-23T08:00:00Z",
            "matchday": 14,
            "schema_version": "2.0",
        },
        "players": [
            {
                "kickbase_id": "",
                "name": "Michael Olise",
                "short_name": "M. Olise",
                "team": "FC Bayern München",
                "team_short": "FCB",
                "position": "MID",
                "recommendation": {
                    "buy_score": 86,
                    "verdict": "BUY",
                    "startelf_probability": 92,
                    "summary_reason": "Hohe Startelf-Sicherheit und starker Performance-Index.",
                },
                "workload": {
                    "risk_level": "LOW",
                    "rest_bonus": False,
                    "minutes_last_7_days": 90,
                    "minutes_last_14_days": 180,
                    "rest_days_until_next_bl": 6,
                    "recent_matches": [
                        {
                            "date": "2026-12-19",
                            "competition": "Bundesliga",
                            "opponent": "RB Leipzig",
                            "minutes_played": 90,
                            "started": True,
                        }
                    ],
                    "upcoming_other_competitions": [],
                },
                "performance": {
                    "index_score": 88,
                    "upside_bonus": 6,
                    "upside_bonus_label": "Scorer-Bonus",
                    "data_source": "fotmob",
                    "minutes_played_season": 1120,
                    "matches_played_season": 14,
                    "luck_status": "FAIR",
                    "goals_actual": 7,
                    "xg": 6.1,
                    "assists_actual": 3,
                    "xa": 5.72,
                    "set_piece_taker": True,
                    "category_scores": {
                        "shooting": 92,
                        "passing": 95,
                        "possession": 84,
                        "defending": 68,
                        "discipline": 88,
                    },
                    "category_weights": {
                        "shooting": 18,
                        "passing": 35,
                        "possession": 25,
                        "defending": 15,
                        "discipline": 7,
                    },
                    "details": {
                        "shooting": {
                            "goals": 7,
                            "xg": 6.1,
                            "xgot": 6.86,
                            "non_penalty_xg": 6.1,
                            "shots": 46,
                            "shots_on_target": 22,
                            "headed_shots": None,
                        },
                        "passing": {
                            "assists": 3,
                            "xa": 5.72,
                            "successful_passes": 585,
                            "successful_passes_pct": 86.4,
                            "accurate_long_balls": 15,
                            "accurate_long_balls_pct": 71.4,
                            "line_breaking_passes": 92,
                            "chances_created": 42,
                            "big_chances_created": 7,
                            "successful_crosses": 20,
                            "successful_crosses_pct": 28.2,
                        },
                        "possession": {
                            "successful_dribbles": 26,
                            "successful_dribbles_pct": 34.2,
                            "duels_won": 62,
                            "duels_won_pct": 41.9,
                            "aerial_duels_won": 1,
                            "aerial_duels_won_pct": 25.0,
                            "touches": 1061,
                            "touches_in_opp_box": 84,
                            "dispossessed": 21,
                            "fouls_won": 20,
                        },
                        "defending": {
                            "defensive_contributions": 25,
                            "tackles": 15,
                            "interceptions": 6,
                            "fouls_committed": 4,
                            "recoveries": 44,
                            "possession_won_final_3rd": 12,
                            "dribbled_past": 8,
                            "clearances": 4,
                            "clean_sheets": 2,
                            "goals_conceded_on_pitch": 9,
                            "xg_against_on_pitch": 11.85,
                        },
                        "discipline": {
                            "yellow_cards": 1,
                            "red_cards": 0,
                        },
                    },
                },
                "prediction": {
                    "expected_points": 168,
                    "range_low": 98,
                    "range_high": 248,
                    "expected_minutes": 84,
                    "confidence": "HIGH",
                    "next_matchday": 15,
                    "next_opponent": "1. FC Köln",
                    "is_home": True,
                    "opponent_difficulty": 2,
                    "breakdown": {
                        "raw_points": 92.4,
                        "scorer_points": 50.8,
                        "team_clean_sheet_bonus": 26.5,
                        "risk_adjustment": -1.7,
                    },
                    "factors": [
                        "Gesetzter Stammspieler (~84 erw. Min., 92 % Startelf)",
                        "Günstiges Heimspiel vs. 1. FC Köln (2/5, +24 % Offensiv-Faktor)",
                        "Starke Rohpunkte-Basis (~92 Pkt. & Standard-Schütze)",
                    ],
                },
                "press": [
                    {
                        "date": "2026-12-21",
                        "source": "Kicker",
                        "sentiment": "POSITIVE",
                        "bullet": "Trainer lobt überragende Kreativität im letzten Drittel.",
                    }
                ],
                "context": {
                    "yellow_cards": 1,
                    "suspension_risk": False,
                    "injured_competitors": [],
                    "upcoming_bundesliga": [
                        {
                            "matchday": 15,
                            "opponent": "1. FC Köln",
                            "is_home": True,
                            "difficulty": 2,
                        }
                    ],
                },
            }
        ],
    }


def test_valid_v2_dataset_passes_strict_validation() -> None:
    dataset = PlayersDataset.model_validate(_valid_v2_payload())
    assert dataset.meta.schema_version == "2.0"
    p = dataset.players[0]
    assert p.performance.data_source == "fotmob"
    assert p.position == "MID"
    assert p.performance.upside_bonus == 6
    assert p.performance.upside_bonus_label == "Scorer-Bonus"
    assert not hasattr(p.performance.category_scores, "physical")
    assert not hasattr(p.performance.details, "physical")
    assert p.performance.category_weights.passing == 35
    assert p.performance.details.shooting.headed_shots is None
    assert p.performance.details.passing.line_breaking_passes == 92
    assert p.prediction is not None
    assert p.prediction.expected_points == 168
    assert p.prediction.confidence == "HIGH"


def test_removed_physical_category_is_rejected() -> None:
    with_phys_score = _valid_v2_payload()
    with_phys_score["players"][0]["performance"]["category_scores"]["physical"] = 50
    with pytest.raises(ValidationError):
        PlayersDataset.model_validate(with_phys_score)

    with_phys_details = _valid_v2_payload()
    with_phys_details["players"][0]["performance"]["details"]["physical"] = {"top_speed_kmh": 33.1}
    with pytest.raises(ValidationError):
        PlayersDataset.model_validate(with_phys_details)


def test_removed_kickbase_point_estimates_are_rejected() -> None:
    for removed_field in ("avg_points_last_5", "avg_raw_points_last_5", "points_per_million"):
        payload = _valid_v2_payload()
        payload["players"][0]["performance"][removed_field] = 120
        with pytest.raises(ValidationError):
            PlayersDataset.model_validate(payload)


def test_invalid_enums_nan_and_out_of_range_are_rejected() -> None:
    bad_source = _valid_v2_payload()
    bad_source["players"][0]["performance"]["data_source"] = "espn_fake"
    with pytest.raises(ValidationError):
        PlayersDataset.model_validate(bad_source)

    bad_cat_score = _valid_v2_payload()
    bad_cat_score["players"][0]["performance"]["category_scores"]["shooting"] = 101
    with pytest.raises(ValidationError):
        PlayersDataset.model_validate(bad_cat_score)

    bad_nan = _valid_v2_payload()
    bad_nan["players"][0]["performance"]["details"]["shooting"]["xg"] = math.nan
    with pytest.raises(ValidationError):
        PlayersDataset.model_validate(bad_nan)

    for valid_pos in ("GK", "DEF", "MID", "FWD"):
        ok_payload = _valid_v2_payload()
        ok_payload["players"][0]["position"] = valid_pos
        assert PlayersDataset.model_validate(ok_payload).players[0].position == valid_pos

    for legacy_or_bad_pos in ("MF", "FW", "STR"):
        bad_pos = _valid_v2_payload()
        bad_pos["players"][0]["position"] = legacy_or_bad_pos
        with pytest.raises(ValidationError):
            PlayersDataset.model_validate(bad_pos)

    for bad_bonus in (-1, 13):
        bad_upside = _valid_v2_payload()
        bad_upside["players"][0]["performance"]["upside_bonus"] = bad_bonus
        with pytest.raises(ValidationError):
            PlayersDataset.model_validate(bad_upside)
