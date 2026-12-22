"""Strict Pydantic v2 schemas for `public/players_data.json` and internal pipeline records."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Position = Literal["GK", "DEF", "MF", "FW"]
Verdict = Literal["BUY", "WATCH", "AVOID"]
RiskLevel = Literal["LOW", "MEDIUM", "HIGH"]
LuckStatus = Literal["OVERPERFORMING", "FAIR", "UNDERPERFORMING"]
PressSentiment = Literal["POSITIVE", "NEUTRAL", "WARNING"]


def _ensure_finite(value: float, digits: int = 2) -> float:
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError("Numeric value must be finite (no NaN or Infinity).")
    return round(float(value), digits)


class StrictBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Meta(StrictBaseModel):
    generated_at: str = Field(min_length=10)
    matchday: int = Field(ge=1, le=38)
    schema_version: str = Field(default="1.0", min_length=1)


class Recommendation(StrictBaseModel):
    buy_score: int = Field(ge=0, le=100)
    verdict: Verdict
    startelf_probability: int = Field(ge=0, le=100)
    summary_reason: str = Field(min_length=1, max_length=140)


class RecentMatch(StrictBaseModel):
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    competition: str = Field(min_length=1)
    opponent: str = Field(min_length=1)
    minutes_played: int = Field(ge=0, le=135)
    started: bool


class UpcomingOtherCompetition(StrictBaseModel):
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    competition: str = Field(min_length=1)
    opponent: str = Field(min_length=1)
    is_home: bool


class Workload(StrictBaseModel):
    risk_level: RiskLevel
    rest_bonus: bool
    minutes_last_7_days: int = Field(ge=0)
    minutes_last_14_days: int = Field(ge=0)
    rest_days_until_next_bl: int = Field(ge=0)
    recent_matches: list[RecentMatch] = Field(default_factory=list)
    upcoming_other_competitions: list[UpcomingOtherCompetition] = Field(default_factory=list)


class KeyMetrics(StrictBaseModel):
    pass_accuracy_pct: float = Field(ge=0.0, le=100.0)
    duels_won_pct: float = Field(ge=0.0, le=100.0)
    shots_per_90: float = Field(ge=0.0)
    key_passes_per_90: float = Field(ge=0.0)
    set_piece_taker: bool

    @field_validator("pass_accuracy_pct", "duels_won_pct", "shots_per_90", "key_passes_per_90")
    @classmethod
    def validate_finite_metrics(cls, value: float) -> float:
        return _ensure_finite(value, digits=1)


class Performance(StrictBaseModel):
    index_score: int = Field(ge=0, le=100)
    avg_points_last_5: int = Field(ge=0)
    avg_raw_points_last_5: int = Field(ge=0)
    points_per_million: float = Field(ge=0.0)
    goals_actual: int = Field(ge=0)
    xg: float = Field(ge=0.0)
    assists_actual: int = Field(ge=0)
    xa: float = Field(ge=0.0)
    luck_status: LuckStatus
    key_metrics: KeyMetrics

    @field_validator("points_per_million", "xg", "xa")
    @classmethod
    def validate_finite_perf(cls, value: float) -> float:
        return _ensure_finite(value, digits=2)


class PressItem(StrictBaseModel):
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    source: str = Field(min_length=1)
    sentiment: PressSentiment
    bullet: str = Field(min_length=1, max_length=260)


class InjuredCompetitor(StrictBaseModel):
    name: str = Field(min_length=1)
    status: str = Field(min_length=1)
    expected_return: str = Field(min_length=1)


class UpcomingBundesligaMatch(StrictBaseModel):
    matchday: int = Field(ge=1, le=38)
    opponent: str = Field(min_length=1)
    is_home: bool
    difficulty: int = Field(ge=1, le=5)


class PlayerContext(StrictBaseModel):
    yellow_cards: int = Field(ge=0)
    suspension_risk: bool
    injured_competitors: list[InjuredCompetitor] = Field(default_factory=list)
    upcoming_bundesliga: list[UpcomingBundesligaMatch] = Field(default_factory=list)


class PlayerRecord(StrictBaseModel):
    kickbase_id: str = Field(default="")
    name: str = Field(min_length=1)
    short_name: str = Field(min_length=1)
    team: str = Field(min_length=1)
    team_short: str = Field(min_length=2, max_length=5)
    position: Position
    recommendation: Recommendation
    workload: Workload
    performance: Performance
    press: list[PressItem] = Field(default_factory=list)
    context: PlayerContext


class PlayersDataset(StrictBaseModel):
    meta: Meta
    players: list[PlayerRecord] = Field(min_length=1)


# ---------------------------------------------------------------------------
# Internal pipeline transport dataclasses (not serialized directly to output)
# ---------------------------------------------------------------------------


@dataclass
class TeamStanding:
    team: str
    team_short: str
    matches: int
    points: int
    goals: int
    goals_against: int
    goal_diff: int
    rank: int
    strength_score: float = 0.0


@dataclass
class TeamFixture:
    date: str  # YYYY-MM-DD
    datetime_utc: str  # ISO-8601 UTC
    competition: str
    team_short: str
    opponent: str
    opponent_short: str
    is_home: bool
    is_finished: bool
    matchday: int | None = None
    event_id: str | None = None
    source: str = "openligadb"


@dataclass
class ScheduleBundle:
    season: int
    current_matchday: int
    standings: dict[str, TeamStanding] = field(default_factory=dict)
    recent_matches_by_team: dict[str, list[TeamFixture]] = field(default_factory=dict)
    upcoming_bl_by_team: dict[str, list[UpcomingBundesligaMatch]] = field(default_factory=dict)
    upcoming_other_by_team: dict[str, list[UpcomingOtherCompetition]] = field(default_factory=dict)
    rest_days_by_team: dict[str, int] = field(default_factory=dict)
    next_bl_date_by_team: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class PlayerAppearance:
    date: str  # YYYY-MM-DD
    competition: str
    opponent: str
    minutes_played: int
    started: bool


@dataclass
class RawPlayerStats:
    name: str
    team: str
    team_short: str
    position: Position
    games: int = 0
    starts: int = 0
    minutes: int = 0
    goals: int = 0
    assists: int = 0
    xg: float = 0.0
    xa: float = 0.0
    shots: int = 0
    shots_on_target: int = 0
    key_passes: int = 0
    yellow_cards: int = 0
    red_cards: int = 0
    saves: int = 0
    goals_conceded: int = 0
    fouls_suffered: int = 0
    xg_buildup: float = 0.0
    xg_chain: float = 0.0
    npg: int = 0
    injury_status: str | None = None
    injury_return: str | None = None
    recent_appearances: list[PlayerAppearance] = field(default_factory=list)
    data_source: str = "understat"


@dataclass
class NewsArticle:
    date: str  # YYYY-MM-DD
    source: str
    title: str
    summary: str
    url: str = ""
    team_short_hint: str | None = None
    is_press_conference: bool = False


@dataclass
class InjuryEntry:
    name: str
    team_short: str
    position: Position | None
    status: str
    expected_return: str
    source: str = "rss"
