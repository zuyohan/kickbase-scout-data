"""Schedule & standings collector (OpenLigaDB primary + optional football-data.org + ESPN Euro fallback)."""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from typing import Any

import httpx

from src.config import (
    DEFAULT_HEADERS,
    ESPN_SOCCER_BASE_URL,
    FOOTBALL_DATA_BASE_URL,
    HTTP_TIMEOUT_SECONDS,
    OPENLIGADB_BASE_URL,
    detect_current_season,
    get_football_data_api_key,
)
from src.models import (
    ScheduleBundle,
    TeamFixture,
    TeamStanding,
    UpcomingBundesligaMatch,
    UpcomingOtherCompetition,
)
from src.utils.matching import resolve_team

logger = logging.getLogger(__name__)


def _parse_iso_datetime(raw: str | None) -> datetime | None:
    if not raw:
        return None
    cleaned = raw.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _normalize_competition_name(raw_name: str) -> str:
    low = raw_name.lower()
    if "bundesliga" in low:
        return "Bundesliga"
    if "dfb" in low or "german cup" in low or "pokal" in low:
        return "DFB-Pokal"
    if "champions" in low or low == "cl" or low == "ucl":
        return "Champions League"
    if "conference" in low or low == "ecl":
        return "Conference League"
    if "europa" in low or low == "el" or low == "uel":
        return "Europa League"
    return raw_name.strip() or "Pokal/International"


def compute_opponent_difficulty(
    opponent_strength: float,
    min_strength: float,
    max_strength: float,
    own_is_home: bool,
) -> int:
    """
    Map opponent strength score to 1 (very easy) .. 5 (very hard).
    Home games for own team reduce difficulty by 0.5 before rounding; away games add 0.5.
    """
    span = max(max_strength - min_strength, 0.01)
    normalized = (opponent_strength - min_strength) / span  # 0.0 .. 1.0
    raw_diff = 1.0 + normalized * 4.0  # 1.0 .. 5.0
    adjusted = raw_diff - 0.5 if own_is_home else raw_diff + 0.5
    return max(1, min(5, int(round(adjusted))))


class ScheduleCollector:
    """Collects Bundesliga fixtures/standings, DFB-Pokal, and European schedules."""

    def __init__(self, client: httpx.Client | None = None) -> None:
        self._owns_client = client is None
        self.client = client or httpx.Client(
            timeout=HTTP_TIMEOUT_SECONDS,
            follow_redirects=True,
            headers=DEFAULT_HEADERS,
        )

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def collect(
        self,
        season: int | None = None,
        now_utc: datetime | None = None,
    ) -> ScheduleBundle:
        target_season = season or detect_current_season()
        ref_now = now_utc or datetime.now(timezone.utc)
        warnings: list[str] = []

        # 1. OpenLigaDB current matchday
        current_matchday = self._fetch_openligadb_current_matchday(warnings)

        # 2. OpenLigaDB Bundesliga standings (auto-fallback to previous season if empty)
        standings = self._fetch_openligadb_standings(target_season, warnings)
        if not standings:
            fallback_season = target_season - 1
            logger.warning(
                "Keine OpenLigaDB-Tabelle für Saison %s gefunden — versuche Saison %s.",
                target_season,
                fallback_season,
            )
            standings = self._fetch_openligadb_standings(fallback_season, warnings)
            if standings:
                target_season = fallback_season

        active_team_shorts = set(standings.keys())

        # 3. OpenLigaDB Bundesliga matches
        bl_matches = self._fetch_openligadb_matches("bl1", target_season, "Bundesliga", active_team_shorts, warnings)

        # Derive current matchday from matches if endpoint failed
        if current_matchday is None:
            current_matchday = self._infer_matchday_from_fixtures(bl_matches, ref_now)

        # 4. OpenLigaDB DFB-Pokal + UCL (zero API key!)
        other_fixtures: list[TeamFixture] = []
        other_fixtures.extend(
            self._fetch_openligadb_matches("dfb", target_season, "DFB-Pokal", active_team_shorts, warnings)
        )
        other_fixtures.extend(
            self._fetch_openligadb_matches("ucl", target_season, "Champions League", active_team_shorts, warnings)
        )

        # 5. Optional football-data.org v4 (CL / EL / ECL) if key provided
        fd_key = get_football_data_api_key()
        if fd_key:
            other_fixtures.extend(
                self._fetch_football_data_europe(fd_key, active_team_shorts, ref_now, warnings)
            )
        else:
            # Public zero-key ESPN fallback for EL / ECL / CL & DFB-Pokal fixtures of German teams
            other_fixtures.extend(
                self._fetch_espn_other_competitions(active_team_shorts, ref_now, warnings)
            )

        # Organize per-team schedules
        bundle = self._assemble_bundle(
            season=target_season,
            current_matchday=current_matchday,
            standings=standings,
            bl_fixtures=bl_matches,
            other_fixtures=other_fixtures,
            ref_now=ref_now,
            warnings=warnings,
        )
        return bundle

    def _fetch_json(self, url: str, headers: dict[str, str] | None = None) -> Any | None:
        try:
            resp = self.client.get(url, headers=headers)
            if resp.status_code != 200:
                logger.warning("HTTP %s bei %s", resp.status_code, url)
                return None
            return resp.json()
        except Exception as exc:
            logger.warning("Abruf fehlgeschlagen (%s): %s", url, exc)
            return None

    def _fetch_openligadb_current_matchday(self, warnings: list[str]) -> int | None:
        data = self._fetch_json(f"{OPENLIGADB_BASE_URL}/getcurrentgroup/bl1")
        if isinstance(data, dict):
            order_id = data.get("groupOrderID")
            if isinstance(order_id, int) and 1 <= order_id <= 38:
                return order_id
        warnings.append("OpenLigaDB getcurrentgroup/bl1 lieferte keinen Spieltag — wird aus Spielplan abgeleitet.")
        return None

    def _fetch_openligadb_standings(
        self, season: int, warnings: list[str]
    ) -> dict[str, TeamStanding]:
        data = self._fetch_json(f"{OPENLIGADB_BASE_URL}/getbltable/bl1/{season}")
        if not isinstance(data, list) or not data:
            warnings.append(f"OpenLigaDB Tabelle bl1/{season} nicht verfügbar.")
            return {}

        standings: dict[str, TeamStanding] = {}
        for idx, row in enumerate(data, start=1):
            if not isinstance(row, dict):
                continue
            raw_name = str(row.get("teamName") or row.get("shortName") or "")
            raw_tla = str(row.get("tla") or "") or None
            canonical, short = resolve_team(raw_name, fallback_short=raw_tla)
            matches = int(row.get("matches") or 0)
            points = int(row.get("points") or 0)
            goals = int(row.get("goals") or 0)
            opp_goals = int(row.get("opponentGoals") or 0)
            goal_diff = int(row.get("goalDiff") if row.get("goalDiff") is not None else (goals - opp_goals))

            denom = max(matches, 1)
            strength = (points / denom) * 2.0 + (goal_diff / denom) * 0.6

            standings[short] = TeamStanding(
                team=canonical,
                team_short=short,
                matches=matches,
                points=points,
                goals=goals,
                goals_against=opp_goals,
                goal_diff=goal_diff,
                rank=idx,
                strength_score=round(strength, 3),
            )
        return standings

    def _fetch_openligadb_matches(
        self,
        league_shortcut: str,
        season: int,
        competition_label: str,
        active_team_shorts: set[str],
        warnings: list[str],
    ) -> list[TeamFixture]:
        data = self._fetch_json(f"{OPENLIGADB_BASE_URL}/getmatchdata/{league_shortcut}/{season}")
        if not isinstance(data, list):
            if league_shortcut == "bl1":
                warnings.append(f"OpenLigaDB Spielplan {league_shortcut}/{season} fehlgeschlagen.")
            return []

        fixtures: list[TeamFixture] = []
        for match in data:
            if not isinstance(match, dict):
                continue
            dt = _parse_iso_datetime(match.get("matchDateTimeUTC") or match.get("matchDateTime"))
            if dt is None:
                continue

            t1 = match.get("team1") or {}
            t2 = match.get("team2") or {}
            name1, short1 = resolve_team(
                str(t1.get("teamName") or t1.get("shortName") or ""),
                fallback_short=str(t1.get("tla") or "") or None,
            )
            name2, short2 = resolve_team(
                str(t2.get("teamName") or t2.get("shortName") or ""),
                fallback_short=str(t2.get("tla") or "") or None,
            )

            group = match.get("group") or {}
            md = group.get("groupOrderID") if isinstance(group.get("groupOrderID"), int) else None
            finished = bool(match.get("matchIsFinished"))
            date_str = dt.date().isoformat()
            iso_utc = dt.isoformat().replace("+00:00", "Z")

            if not active_team_shorts or short1 in active_team_shorts:
                fixtures.append(
                    TeamFixture(
                        date=date_str,
                        datetime_utc=iso_utc,
                        competition=competition_label,
                        team_short=short1,
                        opponent=name2,
                        opponent_short=short2,
                        is_home=True,
                        is_finished=finished,
                        matchday=md if competition_label == "Bundesliga" else None,
                        source="openligadb",
                    )
                )
            if not active_team_shorts or short2 in active_team_shorts:
                fixtures.append(
                    TeamFixture(
                        date=date_str,
                        datetime_utc=iso_utc,
                        competition=competition_label,
                        team_short=short2,
                        opponent=name1,
                        opponent_short=short1,
                        is_home=False,
                        is_finished=finished,
                        matchday=md if competition_label == "Bundesliga" else None,
                        source="openligadb",
                    )
                )

        return fixtures

    def _fetch_football_data_europe(
        self,
        api_key: str,
        active_team_shorts: set[str],
        ref_now: datetime,
        warnings: list[str],
    ) -> list[TeamFixture]:
        date_from = (ref_now.date() - timedelta(days=15)).isoformat()
        date_to = (ref_now.date() + timedelta(days=25)).isoformat()
        headers = {**DEFAULT_HEADERS, "X-Auth-Token": api_key}
        comp_map = {
            "CL": "Champions League",
            "EL": "Europa League",
            "ECL": "Conference League",
        }
        fixtures: list[TeamFixture] = []
        for code, label in comp_map.items():
            url = (
                f"{FOOTBALL_DATA_BASE_URL}/competitions/{code}/matches"
                f"?dateFrom={date_from}&dateTo={date_to}"
            )
            data = self._fetch_json(url, headers=headers)
            if not isinstance(data, dict):
                warnings.append(f"football-data.org ({code}) nicht erreichbar oder Limit erreicht.")
                continue
            for m in data.get("matches", []):
                dt = _parse_iso_datetime(m.get("utcDate"))
                if dt is None:
                    continue
                home = m.get("homeTeam") or {}
                away = m.get("awayTeam") or {}
                h_name, h_short = resolve_team(str(home.get("name") or ""), fallback_short=home.get("tla"))
                a_name, a_short = resolve_team(str(away.get("name") or ""), fallback_short=away.get("tla"))
                finished = m.get("status") in {"FINISHED", "AWARDED"}
                date_str = dt.date().isoformat()
                iso_utc = dt.isoformat().replace("+00:00", "Z")

                if h_short in active_team_shorts:
                    fixtures.append(
                        TeamFixture(
                            date=date_str,
                            datetime_utc=iso_utc,
                            competition=label,
                            team_short=h_short,
                            opponent=a_name,
                            opponent_short=a_short,
                            is_home=True,
                            is_finished=finished,
                            source="football-data",
                        )
                    )
                if a_short in active_team_shorts:
                    fixtures.append(
                        TeamFixture(
                            date=date_str,
                            datetime_utc=iso_utc,
                            competition=label,
                            team_short=a_short,
                            opponent=h_name,
                            opponent_short=h_short,
                            is_home=False,
                            is_finished=finished,
                            source="football-data",
                        )
                    )
        return fixtures

    def _fetch_espn_other_competitions(
        self,
        active_team_shorts: set[str],
        ref_now: datetime,
        warnings: list[str],
    ) -> list[TeamFixture]:
        """
        Zero-key public fallback via ESPN soccer scoreboards/schedules for Europa League,
        Conference League, Champions League, and DFB-Pokal.
        """
        teams_payload = self._fetch_json(f"{ESPN_SOCCER_BASE_URL}/ger.1/teams")
        if not isinstance(teams_payload, dict):
            return []

        sports = teams_payload.get("sports") or []
        leagues = sports[0].get("leagues", []) if sports else []
        teams = leagues[0].get("teams", []) if leagues else []

        window_start = ref_now.date() - timedelta(days=15)
        window_end = ref_now.date() + timedelta(days=25)
        fixtures: list[TeamFixture] = []

        for item in teams:
            team_obj = item.get("team") or {}
            espn_id = str(team_obj.get("id") or "").strip()
            if not espn_id:
                continue
            _, team_short = resolve_team(
                str(team_obj.get("displayName") or ""),
                fallback_short=str(team_obj.get("abbreviation") or "") or None,
            )
            if active_team_shorts and team_short not in active_team_shorts:
                continue

            for suffix in ("", "?fixture=true"):
                sched = self._fetch_json(
                    f"{ESPN_SOCCER_BASE_URL}/all/teams/{espn_id}/schedule{suffix}"
                )
                if not isinstance(sched, dict):
                    continue
                for ev in sched.get("events", []):
                    league_raw = str(
                        (ev.get("league") or {}).get("name")
                        or (ev.get("seasonType") or {}).get("name")
                        or ""
                    )
                    comp = _normalize_competition_name(league_raw)
                    if comp == "Bundesliga":
                        continue

                    dt = _parse_iso_datetime(ev.get("date"))
                    if dt is None:
                        continue
                    ev_date = dt.date()
                    if not (window_start <= ev_date <= window_end):
                        continue

                    comps = ev.get("competitions") or []
                    if not comps:
                        continue
                    comp0 = comps[0]
                    competitors = comp0.get("competitors") or []
                    own_comp = None
                    opp_comp = None
                    for c in competitors:
                        c_id = str((c.get("team") or {}).get("id") or "")
                        if c_id == espn_id:
                            own_comp = c
                        else:
                            opp_comp = c
                    if not own_comp or not opp_comp:
                        continue

                    opp_team = opp_comp.get("team") or {}
                    opp_raw = str(opp_team.get("displayName") or opp_team.get("shortDisplayName") or "Gegner")
                    opp_abbr = str(opp_team.get("abbreviation") or "") or None
                    opp_name, opp_short = resolve_team(opp_raw, fallback_short=opp_abbr)
                    is_home = own_comp.get("homeAway") == "home"
                    completed = bool(
                        ((comp0.get("status") or {}).get("type") or {}).get("completed")
                    )

                    fixtures.append(
                        TeamFixture(
                            date=ev_date.isoformat(),
                            datetime_utc=dt.isoformat().replace("+00:00", "Z"),
                            competition=comp,
                            team_short=team_short,
                            opponent=opp_name,
                            opponent_short=opp_short,
                            is_home=is_home,
                            is_finished=completed,
                            event_id=str(ev.get("id") or "") or None,
                            source="espn",
                        )
                    )

        if not fixtures and not get_football_data_api_key():
            warnings.append("Keine internationalen Zusatzspiele im 35-Tage-Fenster gefunden (oder Winterpause).")
        return fixtures

    def _infer_matchday_from_fixtures(
        self, bl_fixtures: list[TeamFixture], ref_now: datetime
    ) -> int:
        finished_mds = [f.matchday for f in bl_fixtures if f.is_finished and f.matchday]
        if finished_mds:
            return min(34, max(finished_mds))
        upcoming_mds = [
            f.matchday
            for f in bl_fixtures
            if not f.is_finished and f.matchday and f.date >= ref_now.date().isoformat()
        ]
        if upcoming_mds:
            return max(1, min(upcoming_mds))
        return 1

    def _assemble_bundle(
        self,
        season: int,
        current_matchday: int,
        standings: dict[str, TeamStanding],
        bl_fixtures: list[TeamFixture],
        other_fixtures: list[TeamFixture],
        ref_now: datetime,
        warnings: list[str],
    ) -> ScheduleBundle:
        today = ref_now.date()
        recent_cutoff = today - timedelta(days=14)
        upcoming_other_cutoff = today + timedelta(days=21)

        # Deduplicate other fixtures by (team_short, date, competition)
        dedup_other: dict[tuple[str, str, str], TeamFixture] = {}
        for fx in other_fixtures:
            key = (fx.team_short, fx.date, fx.competition)
            if key not in dedup_other or fx.source == "openligadb":
                dedup_other[key] = fx
        all_other = list(dedup_other.values())

        # Precompute league strength range
        strengths = [s.strength_score for s in standings.values()]
        min_strength = min(strengths) if strengths else 0.0
        max_strength = max(strengths) if strengths else 4.0

        recent_by_team: dict[str, list[TeamFixture]] = {}
        upcoming_bl_by_team: dict[str, list[UpcomingBundesligaMatch]] = {}
        upcoming_other_by_team: dict[str, list[UpcomingOtherCompetition]] = {}
        rest_days_by_team: dict[str, int] = {}
        next_bl_date_by_team: dict[str, str] = {}

        all_teams = set(standings.keys()) | {f.team_short for f in bl_fixtures}

        for team_short in sorted(all_teams):
            team_bl = [f for f in bl_fixtures if f.team_short == team_short]
            team_other = [f for f in all_other if f.team_short == team_short]
            combined = team_bl + team_other

            # Recent finished matches (last 14 days, newest first)
            recent: list[TeamFixture] = []
            last_played_date: date | None = None
            for fx in combined:
                fx_date = date.fromisoformat(fx.date)
                is_past = fx.is_finished or fx_date < today
                if is_past:
                    if last_played_date is None or fx_date > last_played_date:
                        last_played_date = fx_date
                    if recent_cutoff <= fx_date <= today:
                        recent.append(fx)

            recent.sort(key=lambda item: item.date, reverse=True)
            recent_by_team[team_short] = recent

            # Upcoming Bundesliga matches (next 4 fixtures)
            future_bl = [
                f
                for f in team_bl
                if not f.is_finished and date.fromisoformat(f.date) >= today
            ]
            future_bl.sort(key=lambda item: (item.date, item.matchday or 99))

            upcoming_bl_models: list[UpcomingBundesligaMatch] = []
            for fx in future_bl[:4]:
                opp_standing = standings.get(fx.opponent_short)
                opp_strength = (
                    opp_standing.strength_score
                    if opp_standing
                    else (min_strength + max_strength) / 2.0
                )
                diff = compute_opponent_difficulty(
                    opponent_strength=opp_strength,
                    min_strength=min_strength,
                    max_strength=max_strength,
                    own_is_home=fx.is_home,
                )
                upcoming_bl_models.append(
                    UpcomingBundesligaMatch(
                        matchday=fx.matchday or min(34, current_matchday + len(upcoming_bl_models) + 1),
                        opponent=fx.opponent,
                        is_home=fx.is_home,
                        difficulty=diff,
                    )
                )
            upcoming_bl_by_team[team_short] = upcoming_bl_models

            if future_bl:
                next_bl_date = date.fromisoformat(future_bl[0].date)
                next_bl_date_by_team[team_short] = future_bl[0].date
                if last_played_date is not None:
                    rest_days_by_team[team_short] = max(0, (next_bl_date - last_played_date).days)
                else:
                    rest_days_by_team[team_short] = 7
            else:
                rest_days_by_team[team_short] = 7

            # Upcoming non-Bundesliga matches (next 21 days)
            future_other = [
                f
                for f in team_other
                if not f.is_finished and today <= date.fromisoformat(f.date) <= upcoming_other_cutoff
            ]
            future_other.sort(key=lambda item: item.date)
            upcoming_other_by_team[team_short] = [
                UpcomingOtherCompetition(
                    date=fx.date,
                    competition=fx.competition,
                    opponent=fx.opponent,
                    is_home=fx.is_home,
                )
                for fx in future_other[:4]
            ]

        return ScheduleBundle(
            season=season,
            current_matchday=current_matchday,
            standings=standings,
            recent_matches_by_team=recent_by_team,
            upcoming_bl_by_team=upcoming_bl_by_team,
            upcoming_other_by_team=upcoming_other_by_team,
            rest_days_by_team=rest_days_by_team,
            next_bl_date_by_team=next_bl_date_by_team,
            warnings=warnings,
        )
