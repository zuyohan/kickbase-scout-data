"""
Kickbase scoring engine implementing Section 4 transparently:
A. Workload, rotation risk & "Schonungs-Bonus"
B. Startelf probability (0-98)
C. Position-normalized Performance-Index (0-100), proxy Kickbase points & Luck-Check
D. Opponent difficulty integration (next 4 Bundesliga fixtures)
E. Weighted Buy-Score (0-100), Verdict (BUY/WATCH/AVOID) & German 1-sentence summary_reason
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from src.collectors.context_collector import ContextBundle
from src.config import SCORING_WEIGHTS, VERDICT_THRESHOLDS
from src.models import (
    KeyMetrics,
    LuckStatus,
    Performance,
    PlayerContext,
    PlayerRecord,
    Position,
    PressItem,
    RawPlayerStats,
    RecentMatch,
    Recommendation,
    RiskLevel,
    ScheduleBundle,
    TeamStanding,
    Verdict,
    Workload,
)
from src.utils.matching import make_short_name, normalize_ascii_simple, player_match_key


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _clamp_int(value: float, low: int, high: int) -> int:
    return int(round(_clamp(value, float(low), float(high))))


def compute_luck_status(
    goals_actual: int,
    assists_actual: int,
    xg: float,
    xa: float,
) -> LuckStatus:
    """Section 4.C Luck-Check: diff = (goals + assists) - (xg + xa)."""
    diff = (goals_actual + assists_actual) - (xg + xa)
    if diff > 2.0:
        return "OVERPERFORMING"
    if diff < -2.0:
        return "UNDERPERFORMING"
    return "FAIR"


def compute_verdict(buy_score: int) -> Verdict:
    """Section 4.E Verdict thresholds."""
    if buy_score >= VERDICT_THRESHOLDS["buy"]:
        return "BUY"
    if buy_score >= VERDICT_THRESHOLDS["watch"]:
        return "WATCH"
    return "AVOID"


class ScoringEngine:
    """Computes complete `PlayerRecord` entries for all Bundesliga players."""

    def score_players(
        self,
        raw_players: list[RawPlayerStats],
        schedule: ScheduleBundle,
        context: ContextBundle,
        press_by_key: dict[str, list[PressItem]],
        now_utc: datetime | None = None,
    ) -> list[PlayerRecord]:
        ref_date = (now_utc or datetime.now(timezone.utc)).date()
        scored: list[PlayerRecord] = []

        for raw in raw_players:
            record = self.score_single_player(
                raw=raw,
                schedule=schedule,
                context=context,
                press_items=press_by_key.get(player_match_key(raw.name, raw.team_short), []),
                ref_date=ref_date,
            )
            scored.append(record)

        scored.sort(
            key=lambda p: (
                -p.recommendation.buy_score,
                -p.performance.index_score,
                -p.recommendation.startelf_probability,
                p.name,
            )
        )
        return scored

    def score_single_player(
        self,
        raw: RawPlayerStats,
        schedule: ScheduleBundle,
        context: ContextBundle,
        press_items: list[PressItem],
        ref_date: date,
    ) -> PlayerRecord:
        p_key = player_match_key(raw.name, raw.team_short)
        name_simple = normalize_ascii_simple(raw.name)
        standing = schedule.standings.get(raw.team_short)
        team_matches = max(standing.matches if standing else 0, raw.games, 1)

        is_self_injured = p_key in context.self_injured_keys
        injured_competitors = context.injured_competitors_by_player_key.get(p_key, [])
        upcoming_bl = schedule.upcoming_bl_by_team.get(raw.team_short, [])[:4]
        upcoming_other = schedule.upcoming_other_by_team.get(raw.team_short, [])
        rest_days = schedule.rest_days_by_team.get(raw.team_short, 7)
        next_bl_date_str = schedule.next_bl_date_by_team.get(raw.team_short)
        next_bl_date = date.fromisoformat(next_bl_date_str) if next_bl_date_str else None

        # A. Workload, rotation & Schonungs-Bonus
        workload, recent_bl_starts, recent_bl_count = self._compute_workload(
            raw=raw,
            schedule=schedule,
            rest_days=rest_days,
            next_bl_date=next_bl_date,
            is_self_injured=is_self_injured,
            ref_date=ref_date,
        )

        # B. Startelf probability (0-98)
        recent_warning_press = self._has_recent_sentiment(press_items, "WARNING", ref_date, days=5)
        recent_positive_press = self._has_recent_sentiment(press_items, "POSITIVE", ref_date, days=5)
        startelf_prob = self._compute_startelf_probability(
            raw=raw,
            team_matches=team_matches,
            recent_bl_starts=recent_bl_starts,
            recent_bl_count=recent_bl_count,
            workload=workload,
            has_warning_press=recent_warning_press,
            has_injured_competitor=len(injured_competitors) > 0,
            is_self_injured=is_self_injured,
        )

        # C. Position-normalized Performance-Index & proxy Kickbase stats
        is_set_piece = (
            name_simple in context.overrides.set_piece_takers
            or (raw.goals - raw.npg >= 2 and raw.data_source == "understat")
        )
        manual_mv_mio = context.overrides.market_values_mio.get(name_simple)
        performance = self._compute_performance(
            raw=raw,
            standing=standing,
            team_matches=team_matches,
            is_set_piece_override=is_set_piece,
            manual_mv_mio=manual_mv_mio,
        )

        # Context: yellow cards & suspension risk (4, 9, 14 yellow cards in Bundesliga)
        suspension_risk = raw.yellow_cards in (4, 9, 14)
        player_context = PlayerContext(
            yellow_cards=raw.yellow_cards,
            suspension_risk=suspension_risk,
            injured_competitors=injured_competitors,
            upcoming_bundesliga=upcoming_bl,
        )

        # E. Weighted Buy-Score & Verdict
        buy_score = self._compute_buy_score(
            startelf_prob=startelf_prob,
            workload=workload,
            performance=performance,
            upcoming_bl=upcoming_bl,
            press_items=press_items,
            suspension_risk=suspension_risk,
            has_injured_competitor=len(injured_competitors) > 0,
            is_self_injured=is_self_injured,
            ref_date=ref_date,
        )
        verdict = compute_verdict(buy_score)
        summary_reason = self._build_summary_reason(
            verdict=verdict,
            startelf_prob=startelf_prob,
            workload=workload,
            performance=performance,
            upcoming_bl=upcoming_bl,
            has_warning_press=recent_warning_press,
            has_positive_press=recent_positive_press,
            suspension_risk=suspension_risk,
            has_injured_competitor=len(injured_competitors) > 0,
            is_self_injured=is_self_injured,
        )

        kickbase_id = context.overrides.kickbase_ids.get(name_simple, "")

        return PlayerRecord(
            kickbase_id=kickbase_id,
            name=raw.name,
            short_name=make_short_name(raw.name),
            team=raw.team,
            team_short=raw.team_short,
            position=raw.position,
            recommendation=Recommendation(
                buy_score=buy_score,
                verdict=verdict,
                startelf_probability=startelf_prob,
                summary_reason=summary_reason,
            ),
            workload=workload,
            performance=performance,
            press=press_items[:3],
            context=player_context,
        )

    # ------------------------------------------------------------------
    # Section 4.A: Workload, Rotation & Schonungs-Bonus
    # ------------------------------------------------------------------

    def _compute_workload(
        self,
        raw: RawPlayerStats,
        schedule: ScheduleBundle,
        rest_days: int,
        next_bl_date: date | None,
        is_self_injured: bool,
        ref_date: date,
    ) -> tuple[Workload, int, int]:
        cutoff_7 = ref_date - timedelta(days=7)
        cutoff_14 = ref_date - timedelta(days=14)
        cutoff_5 = ref_date - timedelta(days=5)

        # Merge exact player appearances with team schedule fixtures (so 0-min rested matches appear!)
        merged_by_key: dict[tuple[str, str], RecentMatch] = {}

        for app in raw.recent_appearances:
            key = (app.date, app.competition)
            merged_by_key[key] = RecentMatch(
                date=app.date,
                competition=app.competition,
                opponent=app.opponent,
                minutes_played=max(0, min(135, app.minutes_played)),
                started=app.started,
            )

        team_recent_fixtures = schedule.recent_matches_by_team.get(raw.team_short, [])
        has_exact_boxscores = len(raw.recent_appearances) > 0

        for fx in team_recent_fixtures:
            key = (fx.date, fx.competition)
            if key not in merged_by_key:
                if has_exact_boxscores:
                    # Player was not in boxscore / unused sub -> 0 minutes played
                    merged_by_key[key] = RecentMatch(
                        date=fx.date,
                        competition=fx.competition,
                        opponent=fx.opponent,
                        minutes_played=0,
                        started=False,
                    )
                else:
                    # Graceful fallback when no match-by-match boxscores are available:
                    # estimate from season average minutes per game
                    avg_min = (raw.minutes / raw.games) if raw.games > 0 else 0.0
                    est_min = 0 if is_self_injured else int(round(_clamp(avg_min, 0.0, 90.0)))
                    merged_by_key[key] = RecentMatch(
                        date=fx.date,
                        competition=fx.competition,
                        opponent=fx.opponent,
                        minutes_played=est_min,
                        started=est_min >= 55,
                    )

        all_recent = sorted(merged_by_key.values(), key=lambda m: m.date, reverse=True)

        # Count recent Bundesliga starts (last 5 BL matches in appearance window)
        bl_history = [m for m in all_recent if m.competition == "Bundesliga"][:5]
        recent_bl_count = len(bl_history)
        recent_bl_starts = sum(1 for m in bl_history if m.started)

        # Last 14 days matches for output & minutes sums
        last_14_matches = [m for m in all_recent if date.fromisoformat(m.date) >= cutoff_14]
        minutes_7 = sum(
            m.minutes_played for m in last_14_matches if date.fromisoformat(m.date) >= cutoff_7
        )
        minutes_14 = sum(m.minutes_played for m in last_14_matches)

        # Non-Bundesliga load & rest-bonus detection
        non_bl_last_5 = [
            m
            for m in last_14_matches
            if m.competition != "Bundesliga" and date.fromisoformat(m.date) >= cutoff_5
        ]
        recent_non_bl_heavy = any(m.minutes_played >= 75 for m in non_bl_last_5) and rest_days <= 4

        upcoming_other = schedule.upcoming_other_by_team.get(raw.team_short, [])

        has_non_bl_near_next_bl = False
        if next_bl_date is not None:
            for m in last_14_matches:
                if m.competition != "Bundesliga":
                    if abs((next_bl_date - date.fromisoformat(m.date)).days) <= 4:
                        has_non_bl_near_next_bl = True
            for u in upcoming_other:
                if abs((date.fromisoformat(u.date) - next_bl_date).days) <= 4:
                    has_non_bl_near_next_bl = True

        # Risk level rules (Section 4.A)
        if (minutes_7 >= 155 and rest_days <= 3) or recent_non_bl_heavy:
            risk_level: RiskLevel = "HIGH"
        elif minutes_7 >= 90 and has_non_bl_near_next_bl:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        # Schonungs-Bonus (Section 4.A)
        avg_bl_minutes = (raw.minutes / raw.games) if raw.games > 0 else 0.0
        is_regular_starter = raw.games >= 3 and avg_bl_minutes >= 60.0
        rest_bonus = (
            not is_self_injured
            and is_regular_starter
            and len(non_bl_last_5) > 0
            and any(m.minutes_played <= 25 for m in non_bl_last_5)
        )

        workload = Workload(
            risk_level=risk_level,
            rest_bonus=rest_bonus,
            minutes_last_7_days=minutes_7,
            minutes_last_14_days=minutes_14,
            rest_days_until_next_bl=rest_days,
            recent_matches=last_14_matches[:5],
            upcoming_other_competitions=upcoming_other[:3],
        )
        return workload, recent_bl_starts, recent_bl_count

    # ------------------------------------------------------------------
    # Section 4.B: Startelf Probability
    # ------------------------------------------------------------------

    def _compute_startelf_probability(
        self,
        raw: RawPlayerStats,
        team_matches: int,
        recent_bl_starts: int,
        recent_bl_count: int,
        workload: Workload,
        has_warning_press: bool,
        has_injured_competitor: bool,
        is_self_injured: bool,
    ) -> int:
        # Season start rate baseline
        season_start_ratio = _clamp(raw.starts / max(team_matches, 1), 0.0, 1.0)
        season_base = 5.0 + season_start_ratio * 85.0

        # Recent 5 BL matches start rate (primary signal when >= 2 recent BL games recorded)
        if recent_bl_count >= 2:
            recent_ratio = recent_bl_starts / recent_bl_count
            recent_base = 8.0 + recent_ratio * 82.0  # 5/5 -> 90%, 0/5 -> 8%
            weight_recent = 0.78 if recent_bl_count >= 4 else 0.62
            prob = weight_recent * recent_base + (1.0 - weight_recent) * season_base
        else:
            prob = season_base

        if raw.games == 0 and recent_bl_starts == 0:
            prob = 5.0

        # Exact Section 4.B adjustments
        if workload.rest_bonus:
            prob += 8.0
        if workload.risk_level == "HIGH":
            prob -= 15.0
        elif workload.risk_level == "MEDIUM":
            prob -= 5.0
        if has_warning_press:
            prob -= 25.0
        if has_injured_competitor:
            prob += 8.0

        if is_self_injured:
            prob = min(prob - 45.0, 15.0)

        return _clamp_int(prob, 0, 98)

    # ------------------------------------------------------------------
    # Section 4.C: Performance Index, Proxy Points & Luck Check
    # ------------------------------------------------------------------

    def _compute_performance(
        self,
        raw: RawPlayerStats,
        standing: TeamStanding | None,
        team_matches: int,
        is_set_piece_override: bool,
        manual_mv_mio: float | None,
    ) -> Performance:
        if raw.games <= 0 or raw.minutes <= 0:
            return Performance(
                index_score=0,
                avg_points_last_5=0,
                avg_raw_points_last_5=0,
                points_per_million=0.0,
                goals_actual=0,
                xg=0.0,
                assists_actual=0,
                xa=0.0,
                luck_status="FAIR",
                key_metrics=KeyMetrics(
                    pass_accuracy_pct=0.0,
                    duels_won_pct=0.0,
                    shots_per_90=0.0,
                    key_passes_per_90=0.0,
                    set_piece_taker=is_set_piece_override,
                ),
            )

        # Smooth per-90 denominator to avoid tiny-sample spikes (< 180 min)
        effective_90s = max(raw.minutes, 135) / 90.0
        xg_xa_per_90 = (raw.xg + raw.xa) / effective_90s
        shots_per_90 = round(raw.shots / effective_90s, 1)
        key_passes_per_90 = round(raw.key_passes / effective_90s, 1)
        minutes_share = _clamp(raw.minutes / max(team_matches * 90.0, 90.0), 0.0, 1.0)

        # Team defensive / control strength from OpenLigaDB standings
        ga_per_game = (
            standing.goals_against / max(standing.matches, 1) if standing else 1.5
        )
        team_def_score = _clamp((2.6 - ga_per_game) / 1.9, 0.0, 1.0)
        team_att_score = _clamp(
            (standing.goals / max(standing.matches, 1)) / 2.5 if standing else 0.55,
            0.0,
            1.0,
        )

        # Position-normalized index_score (0..100)
        pos: Position = raw.position
        if pos == "GK":
            saves_per_90 = raw.saves / effective_90s
            saves_norm = _clamp(saves_per_90 / 4.0, 0.0, 1.0)
            raw_index = (
                0.42 * minutes_share
                + 0.33 * team_def_score
                + 0.25 * saves_norm
            ) * 100.0
        elif pos == "DEF":
            xg_xa_norm = _clamp(xg_xa_per_90 / 0.24, 0.0, 1.0)
            kp_norm = _clamp(key_passes_per_90 / 1.4, 0.0, 1.0)
            shots_norm = _clamp(shots_per_90 / 1.1, 0.0, 1.0)
            raw_index = (
                0.36 * minutes_share
                + 0.26 * team_def_score
                + 0.16 * xg_xa_norm
                + 0.14 * kp_norm
                + 0.08 * shots_norm
            ) * 100.0
        elif pos == "MF":
            xg_xa_norm = _clamp(xg_xa_per_90 / 0.58, 0.0, 1.0)
            kp_norm = _clamp(key_passes_per_90 / 2.5, 0.0, 1.0)
            shots_norm = _clamp(shots_per_90 / 2.4, 0.0, 1.0)
            buildup_bonus = (
                _clamp((raw.xg_buildup / effective_90s) / 0.55, 0.0, 1.0)
                if raw.xg_buildup > 0
                else (0.5 * team_att_score + 0.5 * minutes_share)
            )
            raw_index = (
                0.28 * minutes_share
                + 0.28 * xg_xa_norm
                + 0.20 * kp_norm
                + 0.12 * shots_norm
                + 0.12 * buildup_bonus
            ) * 100.0
        else:  # FW
            xg_xa_norm = _clamp(xg_xa_per_90 / 0.85, 0.0, 1.0)
            shots_norm = _clamp(shots_per_90 / 3.6, 0.0, 1.0)
            kp_norm = _clamp(key_passes_per_90 / 2.0, 0.0, 1.0)
            raw_index = (
                0.24 * minutes_share
                + 0.42 * xg_xa_norm
                + 0.20 * shots_norm
                + 0.14 * kp_norm
            ) * 100.0

        # Small reliability dampener for low total minutes (< 270 min)
        sample_factor = _clamp(0.55 + 0.45 * (raw.minutes / 270.0), 0.55, 1.0)
        index_score = _clamp_int(raw_index * sample_factor, 10, 99)

        # Realistic Kickbase proxy points (raw & total)
        raw_base_by_pos = {"GK": 68, "DEF": 64, "MF": 66, "FW": 44}[pos]
        avg_raw_points = _clamp_int(
            (raw_base_by_pos * (0.45 + 0.85 * (index_score / 100.0)))
            * (0.55 + 0.45 * minutes_share),
            8,
            130,
        )
        scorer_bonus = (
            ((raw.goals * 26.0 + raw.assists * 16.0) / max(raw.games, 1))
            + team_att_score * 18.0
        )
        avg_total_points = _clamp_int(avg_raw_points + scorer_bonus, avg_raw_points, 225)

        # Points per million (exact if manual MV provided, otherwise realistic Kickbase MV proxy)
        if manual_mv_mio and manual_mv_mio > 0:
            est_mv_mio = manual_mv_mio
        else:
            est_mv_mio = _clamp(
                1.5 + ((index_score / 100.0) ** 2.3) * 44.0 * (0.4 + 0.6 * minutes_share),
                1.0,
                65.0,
            )
        ppm = round(_clamp(avg_total_points / (est_mv_mio * 1.15), 0.5, 15.0), 1)

        # Calibrated pass accuracy & duel percentage approximations (strictly finite)
        pass_base = {"GK": 76.0, "DEF": 84.5, "MF": 82.0, "FW": 74.5}[pos]
        pass_acc = round(
            _clamp(pass_base + (team_att_score - 0.5) * 9.0 + (index_score - 55) * 0.08, 62.0, 94.5),
            1,
        )
        duel_base = {"GK": 72.0, "DEF": 58.0, "MF": 51.5, "FW": 45.5}[pos]
        duels_won = round(
            _clamp(duel_base + (index_score - 55) * 0.14 + (team_def_score - 0.5) * 6.0, 35.0, 82.0),
            1,
        )

        set_piece_taker = is_set_piece_override or (
            key_passes_per_90 >= 2.2 and raw.minutes >= 270 and pos in ("MF", "DEF")
        )

        luck_status = compute_luck_status(
            goals_actual=raw.goals,
            assists_actual=raw.assists,
            xg=raw.xg,
            xa=raw.xa,
        )

        return Performance(
            index_score=index_score,
            avg_points_last_5=avg_total_points,
            avg_raw_points_last_5=avg_raw_points,
            points_per_million=ppm,
            goals_actual=raw.goals,
            xg=round(raw.xg, 2),
            assists_actual=raw.assists,
            xa=round(raw.xa, 2),
            luck_status=luck_status,
            key_metrics=KeyMetrics(
                pass_accuracy_pct=pass_acc,
                duels_won_pct=duels_won,
                shots_per_90=shots_per_90,
                key_passes_per_90=key_passes_per_90,
                set_piece_taker=set_piece_taker,
            ),
        )

    # ------------------------------------------------------------------
    # Section 4.E: Final Buy-Score & German Summary Reason
    # ------------------------------------------------------------------

    def _compute_buy_score(
        self,
        startelf_prob: int,
        workload: Workload,
        performance: Performance,
        upcoming_bl: list,
        press_items: list[PressItem],
        suspension_risk: bool,
        has_injured_competitor: bool,
        is_self_injured: bool,
        ref_date: date,
    ) -> int:
        # 1. Startelf & Belastung (35%)
        workload_adj = 4.0 if workload.rest_bonus else 0.0
        if workload.risk_level == "HIGH":
            workload_adj -= 12.0
        elif workload.risk_level == "MEDIUM":
            workload_adj -= 4.0
        startelf_component = _clamp(startelf_prob + workload_adj, 0.0, 100.0)

        # 2. Performance-Index (30%) + Breakout-Bonus bei UNDERPERFORMING
        perf_adj = 0.0
        if performance.luck_status == "UNDERPERFORMING":
            perf_adj = 5.0
        elif performance.luck_status == "OVERPERFORMING":
            perf_adj = -3.0
        perf_component = _clamp(performance.index_score + perf_adj, 0.0, 100.0)

        # 3. Spielplan-Score der nächsten 3-4 BL-Spiele (20%)
        if upcoming_bl:
            avg_diff = sum(fx.difficulty for fx in upcoming_bl[:4]) / len(upcoming_bl[:4])
            # diff=1 -> ~96, diff=3 -> ~55, diff=5 -> ~14
            schedule_component = _clamp(116.5 - avg_diff * 20.5, 10.0, 98.0)
        else:
            schedule_component = 55.0

        # 4. Trainer-Radar / Presse-Sentiment der letzten 5 Tage (10%)
        recent_press = [
            item
            for item in press_items
            if (ref_date - date.fromisoformat(item.date)).days <= 5
        ]
        press_component = 55.0
        if recent_press:
            pos_cnt = sum(1 for i in recent_press if i.sentiment == "POSITIVE")
            warn_cnt = sum(1 for i in recent_press if i.sentiment == "WARNING")
            if warn_cnt > 0:
                press_component = 15.0 if warn_cnt >= pos_cnt else 35.0
            elif pos_cnt > 0:
                press_component = 92.0

        # 5. Kader-Kontext (5%)
        context_component = 60.0
        if suspension_risk:
            context_component -= 40.0
        if has_injured_competitor:
            context_component += 35.0
        context_component = _clamp(context_component, 0.0, 100.0)

        total = (
            SCORING_WEIGHTS["startelf_workload"] * startelf_component
            + SCORING_WEIGHTS["performance"] * perf_component
            + SCORING_WEIGHTS["schedule"] * schedule_component
            + SCORING_WEIGHTS["press"] * press_component
            + SCORING_WEIGHTS["context"] * context_component
        )

        if is_self_injured:
            total = min(total, 28.0)

        return _clamp_int(total, 0, 100)

    def _has_recent_sentiment(
        self,
        press_items: list[PressItem],
        sentiment: str,
        ref_date: date,
        days: int = 5,
    ) -> bool:
        for item in press_items:
            if item.sentiment != sentiment:
                continue
            try:
                if (ref_date - date.fromisoformat(item.date)).days <= days:
                    return True
            except ValueError:
                continue
        return False

    def _build_summary_reason(
        self,
        verdict: Verdict,
        startelf_prob: int,
        workload: Workload,
        performance: Performance,
        upcoming_bl: list,
        has_warning_press: bool,
        has_positive_press: bool,
        suspension_risk: bool,
        has_injured_competitor: bool,
        is_self_injured: bool,
    ) -> str:
        avg_diff = (
            sum(fx.difficulty for fx in upcoming_bl[:3]) / len(upcoming_bl[:3])
            if upcoming_bl
            else 3.0
        )

        positives: list[str] = []
        negatives: list[str] = []

        if is_self_injured:
            negatives.append("aktuell verletzt/fraglich")
        if workload.rest_bonus:
            positives.append("Schonungs-Bonus unter der Woche")
        if startelf_prob >= 80:
            positives.append("hohe Startelf-Sicherheit")
        elif startelf_prob <= 35:
            negatives.append("geringe Startelf-Chance")

        if performance.index_score >= 75:
            positives.append("starker Performance-Index")
        elif performance.index_score <= 40:
            negatives.append("schwacher Performance-Trend")

        if performance.luck_status == "UNDERPERFORMING":
            positives.append("Breakout-Potenzial laut xG/xA")
        elif performance.luck_status == "OVERPERFORMING":
            negatives.append("Regressionsrisiko über xG/xA")

        if avg_diff <= 2.3:
            positives.append("machbare nächste Gegner")
        elif avg_diff >= 3.8:
            negatives.append("schweres Bundesliga-Programm")

        if workload.risk_level == "HIGH":
            negatives.append("hohes Rotationsrisiko")
        if has_warning_press:
            negatives.append("Warnung aus aktueller Presse")
        if has_positive_press:
            positives.append("positives Trainer-Feedback")
        if suspension_risk:
            negatives.append("akute Gelbsperre droht")
        if has_injured_competitor:
            positives.append("Konkurrenz verletzt")

        def _ucfirst(text: str) -> str:
            return text[0].upper() + text[1:] if text else text

        if verdict == "BUY":
            drivers = positives[:2] or ["starke Gesamtwertung", "solide Startelf-Aussichten"]
            reason = f"{_ucfirst(drivers[0])} und {drivers[1]}." if len(drivers) >= 2 else f"{_ucfirst(drivers[0])}."
        elif verdict == "AVOID":
            drivers = negatives[:2] or ["geringe Einsatzchancen", "unterdurchschnittlicher Index"]
            reason = (
                f"{_ucfirst(drivers[0])} und {drivers[1]} sprechen gegen einen Kauf."
                if len(drivers) >= 2
                else f"{_ucfirst(drivers[0])} spricht gegen einen Kauf."
            )
        else:
            pos_part = positives[0] if positives else "solide Basiswerte"
            neg_part = negatives[0] if negatives else "überschaubares Upside"
            reason = f"{_ucfirst(pos_part)}, aber {neg_part}."

        return reason[:117].rstrip() + "…" if len(reason) > 120 else reason
