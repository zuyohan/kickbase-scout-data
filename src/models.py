"""Strict Pydantic v2 schemas (schema_version 2.0) for `public/players_data.json` and internal records."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Position = Literal["GK", "DEF", "MID", "FWD"]
Verdict = Literal["BUY", "WATCH", "AVOID"]
RiskLevel = Literal["LOW", "MEDIUM", "HIGH"]
LuckStatus = Literal["OVERPERFORMING", "FAIR", "UNDERPERFORMING"]
PressSentiment = Literal["POSITIVE", "NEUTRAL", "WARNING"]
PerformanceDataSource = Literal["fotmob", "mixed", "fallback"]
UnavailableType = Literal["INJURED", "SUSPENDED"]
PredictedXiStatus = Literal["STARTER", "BENCH", "UNKNOWN"]
HealthStatus = Literal["FIT", "DOUBTFUL", "INJURED", "SUSPENDED"]
FitForNextMatch = Literal["YES", "MAYBE", "NO"]
CompetitionLevel = Literal["COMPETITOR_INJURED", "LOW_COMPETITION", "NORMAL", "HIGH_COMPETITION"]
PredictionConfidence = Literal["HIGH", "MEDIUM", "LOW"]


def _ensure_finite(value: float, digits: int = 2) -> float:
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError("Numeric value must be finite (no NaN or Infinity).")
    return round(float(value), digits)


def _ensure_optional_finite(value: float | None, digits: int = 2) -> float | None:
    if value is None:
        return None
    return _ensure_finite(value, digits=digits)


class StrictBaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Meta(StrictBaseModel):
    generated_at: str = Field(min_length=10)
    matchday: int = Field(ge=1, le=38)
    schema_version: str = Field(default="2.0", min_length=1)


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


class CategoryScores(StrictBaseModel):
    shooting: int | None = Field(default=None, ge=0, le=100)
    passing: int | None = Field(default=None, ge=0, le=100)
    possession: int | None = Field(default=None, ge=0, le=100)
    defending: int | None = Field(default=None, ge=0, le=100)
    discipline: int | None = Field(default=None, ge=0, le=100)
    goalkeeping: int | None = Field(default=None, ge=0, le=100)
    distribution: int | None = Field(default=None, ge=0, le=100)


class CategoryWeights(StrictBaseModel):
    shooting: int = Field(default=0, ge=0, le=100)
    passing: int = Field(default=0, ge=0, le=100)
    possession: int = Field(default=0, ge=0, le=100)
    defending: int = Field(default=0, ge=0, le=100)
    discipline: int = Field(default=0, ge=0, le=100)
    goalkeeping: int | None = Field(default=None, ge=0, le=100)
    distribution: int | None = Field(default=None, ge=0, le=100)


class ShootingDetails(StrictBaseModel):
    goals: int | None = Field(default=None, ge=0)
    xg: float | None = Field(default=None, ge=0.0)
    xgot: float | None = Field(default=None, ge=0.0)
    non_penalty_xg: float | None = Field(default=None, ge=0.0)
    shots: int | None = Field(default=None, ge=0)
    shots_on_target: int | None = Field(default=None, ge=0)
    headed_shots: int | None = Field(default=None, ge=0)

    @field_validator("xg", "xgot", "non_penalty_xg")
    @classmethod
    def validate_floats(cls, value: float | None) -> float | None:
        return _ensure_optional_finite(value, digits=2)


class PassingDetails(StrictBaseModel):
    assists: int | None = Field(default=None, ge=0)
    xa: float | None = Field(default=None, ge=0.0)
    successful_passes: int | None = Field(default=None, ge=0)
    successful_passes_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    accurate_long_balls: int | None = Field(default=None, ge=0)
    accurate_long_balls_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    line_breaking_passes: int | None = Field(default=None, ge=0)
    chances_created: int | None = Field(default=None, ge=0)
    big_chances_created: int | None = Field(default=None, ge=0)
    successful_crosses: int | None = Field(default=None, ge=0)
    successful_crosses_pct: float | None = Field(default=None, ge=0.0, le=100.0)

    @field_validator("xa")
    @classmethod
    def validate_xa(cls, value: float | None) -> float | None:
        return _ensure_optional_finite(value, digits=2)

    @field_validator("successful_passes_pct", "accurate_long_balls_pct", "successful_crosses_pct")
    @classmethod
    def validate_pcts(cls, value: float | None) -> float | None:
        return _ensure_optional_finite(value, digits=1)


class PossessionDetails(StrictBaseModel):
    successful_dribbles: int | None = Field(default=None, ge=0)
    successful_dribbles_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    duels_won: int | None = Field(default=None, ge=0)
    duels_won_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    aerial_duels_won: int | None = Field(default=None, ge=0)
    aerial_duels_won_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    touches: int | None = Field(default=None, ge=0)
    touches_in_opp_box: int | None = Field(default=None, ge=0)
    dispossessed: int | None = Field(default=None, ge=0)
    fouls_won: int | None = Field(default=None, ge=0)

    @field_validator("successful_dribbles_pct", "duels_won_pct", "aerial_duels_won_pct")
    @classmethod
    def validate_pcts(cls, value: float | None) -> float | None:
        return _ensure_optional_finite(value, digits=1)


class DefendingDetails(StrictBaseModel):
    defensive_contributions: int | None = Field(default=None, ge=0)
    tackles: int | None = Field(default=None, ge=0)
    interceptions: int | None = Field(default=None, ge=0)
    fouls_committed: int | None = Field(default=None, ge=0)
    recoveries: int | None = Field(default=None, ge=0)
    possession_won_final_3rd: int | None = Field(default=None, ge=0)
    dribbled_past: int | None = Field(default=None, ge=0)
    clearances: int | None = Field(default=None, ge=0)
    clean_sheets: int | None = Field(default=None, ge=0)
    goals_conceded_on_pitch: int | None = Field(default=None, ge=0)
    xg_against_on_pitch: float | None = Field(default=None, ge=0.0)

    @field_validator("xg_against_on_pitch")
    @classmethod
    def validate_xg_against(cls, value: float | None) -> float | None:
        return _ensure_optional_finite(value, digits=2)


class DisciplineDetails(StrictBaseModel):
    yellow_cards: int | None = Field(default=None, ge=0)
    red_cards: int | None = Field(default=None, ge=0)


class GoalkeepingDetails(StrictBaseModel):
    saves: int | None = Field(default=None, ge=0)
    save_percentage: float | None = Field(default=None, ge=0.0, le=100.0)
    goals_conceded: int | None = Field(default=None, ge=0)
    goals_prevented: float | None = Field(default=None)
    clean_sheets: int | None = Field(default=None, ge=0)
    penalties_saved: int | None = Field(default=None, ge=0)
    penalties_conceded: int | None = Field(default=None, ge=0)
    penalty_save_percentage: float | None = Field(default=None, ge=0.0, le=100.0)
    errors_led_to_goal: int | None = Field(default=None, ge=0)
    acted_as_sweeper: int | None = Field(default=None, ge=0)
    high_claims: int | None = Field(default=None, ge=0)

    @field_validator("save_percentage", "penalty_save_percentage")
    @classmethod
    def validate_gk_pcts(cls, value: float | None) -> float | None:
        return _ensure_optional_finite(value, digits=1)

    @field_validator("goals_prevented")
    @classmethod
    def validate_goals_prevented(cls, value: float | None) -> float | None:
        return _ensure_optional_finite(value, digits=2)


class DistributionDetails(StrictBaseModel):
    successful_passes: int | None = Field(default=None, ge=0)
    pass_accuracy_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    accurate_long_balls: int | None = Field(default=None, ge=0)
    long_ball_accuracy_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    expected_assists: float | None = Field(default=None, ge=0.0)

    @field_validator("pass_accuracy_pct", "long_ball_accuracy_pct")
    @classmethod
    def validate_dist_pcts(cls, value: float | None) -> float | None:
        return _ensure_optional_finite(value, digits=1)

    @field_validator("expected_assists")
    @classmethod
    def validate_dist_xa(cls, value: float | None) -> float | None:
        return _ensure_optional_finite(value, digits=2)


class PerformanceDetails(StrictBaseModel):
    shooting: ShootingDetails = Field(default_factory=ShootingDetails)
    passing: PassingDetails = Field(default_factory=PassingDetails)
    possession: PossessionDetails = Field(default_factory=PossessionDetails)
    defending: DefendingDetails = Field(default_factory=DefendingDetails)
    discipline: DisciplineDetails = Field(default_factory=DisciplineDetails)
    goalkeeping: GoalkeepingDetails | None = Field(default=None)
    distribution: DistributionDetails | None = Field(default=None)


class Performance(StrictBaseModel):
    index_score: int = Field(ge=0, le=100)
    upside_bonus: int = Field(default=0, ge=0, le=12)
    upside_bonus_label: str | None = Field(default=None)
    data_source: PerformanceDataSource
    minutes_played_season: int = Field(ge=0)
    matches_played_season: int = Field(ge=0)
    luck_status: LuckStatus
    goals_actual: int = Field(ge=0)
    xg: float = Field(ge=0.0)
    assists_actual: int = Field(ge=0)
    xa: float = Field(ge=0.0)
    set_piece_taker: bool
    category_scores: CategoryScores
    category_weights: CategoryWeights = Field(default_factory=CategoryWeights)
    details: PerformanceDetails

    @field_validator("xg", "xa")
    @classmethod
    def validate_perf_floats(cls, value: float) -> float:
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


class PlayerAvailability(StrictBaseModel):
    starts_season: int = Field(default=0, ge=0)
    team_matches_season: int = Field(default=0, ge=0)
    minutes_played_season: int = Field(default=0, ge=0)
    start_rate_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    minutes_rate_pct: float = Field(default=0.0, ge=0.0, le=100.0)

    @field_validator("start_rate_pct", "minutes_rate_pct")
    @classmethod
    def validate_rates(cls, value: float) -> float:
        return _ensure_finite(value, digits=1)


class PlayerHealth(StrictBaseModel):
    status: HealthStatus = "FIT"
    reason: str | None = Field(default=None)
    expected_return: str | None = Field(default=None)
    estimated_days_out: int | None = Field(default=0, ge=0)
    fit_for_next_bl_match: FitForNextMatch = "YES"
    prognosis_note: str = Field(default="Fit und einsatzbereit.", min_length=1, max_length=180)


class CompetitionStatus(StrictBaseModel):
    level: CompetitionLevel = "NORMAL"
    total_competitors: int = Field(default=0, ge=0)
    injured_count: int = Field(default=0, ge=0)
    injured_names: list[str] = Field(default_factory=list)


class PlayerContext(StrictBaseModel):
    yellow_cards: int = Field(ge=0)
    suspension_risk: bool
    injured_competitors: list[InjuredCompetitor] = Field(default_factory=list)
    upcoming_bundesliga: list[UpcomingBundesligaMatch] = Field(default_factory=list)
    competition_status: CompetitionStatus = Field(default_factory=CompetitionStatus)


class PredictionBreakdown(StrictBaseModel):
    raw_points: float
    scorer_points: float
    team_clean_sheet_bonus: float
    risk_adjustment: float

    @field_validator("raw_points", "scorer_points", "team_clean_sheet_bonus", "risk_adjustment")
    @classmethod
    def validate_breakdown_floats(cls, value: float) -> float:
        return _ensure_finite(value, digits=1)


class MatchdayPrediction(StrictBaseModel):
    expected_points: int = Field(ge=-20, le=260)
    range_low: int = Field(ge=-50, le=260)
    range_high: int = Field(ge=-20, le=350)
    expected_minutes: int = Field(ge=0, le=90)
    confidence: PredictionConfidence
    next_matchday: int | None = Field(default=None, ge=1, le=38)
    next_opponent: str | None = Field(default=None)
    is_home: bool | None = Field(default=None)
    opponent_difficulty: int | None = Field(default=None, ge=1, le=5)
    breakdown: PredictionBreakdown
    factors: list[str] = Field(default_factory=list, max_length=5)


class PlayerRecord(StrictBaseModel):
    kickbase_id: str = Field(default="")
    name: str = Field(min_length=1)
    short_name: str = Field(min_length=1)
    team: str = Field(min_length=1)
    team_short: str = Field(min_length=2, max_length=5)
    position: Position
    recommendation: Recommendation
    availability: PlayerAvailability = Field(default_factory=PlayerAvailability)
    health: PlayerHealth = Field(default_factory=PlayerHealth)
    workload: Workload
    performance: Performance
    prediction: MatchdayPrediction | None = Field(default=None)
    press: list[PressItem] = Field(default_factory=list)
    context: PlayerContext


class TeamLastMatch(StrictBaseModel):
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    competition: str = Field(min_length=1)
    opponent: str = Field(min_length=1)
    is_home: bool
    result: str | None = Field(default=None)


class TeamUnavailablePlayer(StrictBaseModel):
    name: str = Field(min_length=1)
    position: Position | None = Field(default=None)
    type: UnavailableType
    reason: str = Field(min_length=1)
    expected_return: str | None = Field(default=None)


class TeamInfo(StrictBaseModel):
    team: str = Field(min_length=1)
    team_short: str = Field(min_length=2, max_length=5)
    last_match: TeamLastMatch | None = Field(default=None)
    unavailable_players: list[TeamUnavailablePlayer] = Field(default_factory=list)


class PlayersDataset(StrictBaseModel):
    meta: Meta
    players: list[PlayerRecord] = Field(min_length=1)
    teams: dict[str, TeamInfo] = Field(default_factory=dict)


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
    goals_for: int | None = None
    goals_against: int | None = None

    @property
    def result_str(self) -> str | None:
        if self.goals_for is None or self.goals_against is None:
            return None
        return f"{self.goals_for}:{self.goals_against}"


@dataclass
class ScheduleBundle:
    season: int
    current_matchday: int
    standings: dict[str, TeamStanding] = field(default_factory=dict)
    recent_matches_by_team: dict[str, list[TeamFixture]] = field(default_factory=dict)
    last_match_by_team: dict[str, TeamFixture] = field(default_factory=dict)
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
    save_percentage: float | None = None
    goals_prevented: float | None = None
    goals_conceded: int = 0
    fouls_suffered: int = 0
    xg_buildup: float = 0.0
    xg_chain: float = 0.0
    npg: int = 0
    fotmob_id: int | None = None
    fotmob_rating: float | None = None
    injury_status: str | None = None
    injury_return: str | None = None
    injury_reported_date: str | None = None
    injury_confirmed_by_fotmob: bool = False
    suspension_status: str | None = None
    position_overridden: bool = False
    predicted_xi_status: PredictedXiStatus = "UNKNOWN"
    recent_appearances: list[PlayerAppearance] = field(default_factory=list)
    data_source: str = "fotmob"
    performance_source: PerformanceDataSource = "fallback"
    performance_details: PerformanceDetails = field(default_factory=PerformanceDetails)


@dataclass
class NewsArticle:
    date: str  # YYYY-MM-DD
    source: str
    title: str
    summary: str
    url: str = ""
    team_short_hint: str | None = None
    team_short_hints: list[str] = field(default_factory=list)
    is_press_conference: bool = False


@dataclass
class InjuryEntry:
    name: str
    team_short: str
    position: Position | None
    status: str
    expected_return: str
    source: str = "rss"
    unavailable_type: UnavailableType = "INJURED"
    reported_date: str | None = None
    confirmed_by_fotmob: bool = False
