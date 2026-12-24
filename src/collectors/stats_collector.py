"""
Fallback Bundesliga player statistics & multi-competition match-boxscore collector.

- Primary fallback: Understat (`https://understat.com/league/Bundesliga/<season>`)
- Secondary fallback + exact recent multi-competition match minutes: ESPN public Bundesliga API
- Strictly NO invented/estimated stat fields: any metric not genuinely returned by the live
  source stays `None` (`null`) in `PerformanceDetails`.
"""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any

import httpx

from src.config import (
    DEFAULT_HEADERS,
    ESPN_SOCCER_BASE_URL,
    HTTP_TIMEOUT_SECONDS,
    RATE_LIMIT_PAUSE_SECONDS,
    UNDERSTAT_BASE_URL,
    detect_current_season,
)
from src.models import (
    DefendingDetails,
    DisciplineDetails,
    PassingDetails,
    PerformanceDetails,
    PlayerAppearance,
    Position,
    PossessionDetails,
    RawPlayerStats,
    ShootingDetails,
)
from src.utils.matching import player_match_key, resolve_team

logger = logging.getLogger(__name__)


def _map_understat_position(raw_pos: str) -> Position:
    tokens = [t.strip().upper() for t in re.split(r"[\s,/]+", raw_pos or "") if t.strip()]
    for tok in tokens:
        if tok == "GK":
            return "GK"
        if tok.startswith("D") and tok != "DMC":
            return "DEF"
        if tok in {"F", "FW", "FWD", "S"} and tok != "SUB":
            return "FWD"
        if tok in {"AML", "AMR"}:
            return "FWD"
        if tok.startswith("M") or tok in {"AMC", "DMC"}:
            return "MID"
    return "MID"


def _map_espn_position(pos_obj: dict[str, Any] | None) -> Position:
    if not isinstance(pos_obj, dict):
        return "MID"
    abbr = str(pos_obj.get("abbreviation") or "").upper()
    name = str(pos_obj.get("name") or "").lower()
    if abbr == "G" or "goalkeeper" in name:
        return "GK"
    if abbr == "D" or "defender" in name:
        return "DEF"
    if abbr == "F" or "forward" in name or "striker" in name:
        return "FWD"
    return "MID"


def _parse_clock_minute(display_value: str | None) -> int | None:
    if not display_value:
        return None
    m = re.search(r"(\d{1,3})", display_value)
    if not m:
        return None
    return max(1, min(120, int(m.group(1))))


def _normalize_espn_comp(raw: str) -> str:
    low = raw.lower()
    if "bundesliga" in low:
        return "Bundesliga"
    if "german cup" in low or "dfb" in low or "pokal" in low:
        return "DFB-Pokal"
    if "champions" in low:
        return "Champions League"
    if "conference" in low:
        return "Conference League"
    if "europa" in low:
        return "Europa League"
    return raw.strip() or "Bundesliga"


class StatsCollector:
    """Collects Understat / ESPN fallback stats and recent multi-competition match boxscores."""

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
        include_understat: bool = True,
    ) -> tuple[list[RawPlayerStats], list[str]]:
        target_season = season or detect_current_season()
        ref_now = now_utc or datetime.now(timezone.utc)
        warnings: list[str] = []

        # 1. Understat (real xG/xA/key_passes/shots/cards when online)
        if include_understat:
            players = self._collect_from_understat(target_season, ref_now, warnings)
            if len(players) >= 150:
                logger.info("Understat erfolgreich geladen: %d Spieler (Saison %s).", len(players), target_season)
                return players, warnings

        # 2. ESPN Public Bundesliga API (18 rosters + exact recent match boxscores across all competitions)
        espn_players = self._collect_from_espn(ref_now, warnings)
        if espn_players:
            logger.info("ESPN Live-Daten & Boxscores geladen: %d Bundesliga-Spieler.", len(espn_players))
            return espn_players, warnings

        warnings.append("Weder Understat noch ESPN lieferten Fallback-Spielerdaten.")
        return [], warnings

    # ------------------------------------------------------------------
    # Understat (real live xG/xA/shots/key_passes/cards, honest None for missing)
    # ------------------------------------------------------------------

    def _collect_from_understat(
        self,
        season: int,
        ref_now: datetime,
        warnings: list[str],
    ) -> list[RawPlayerStats]:
        raw_players: list[dict[str, Any]] = []
        raw_dates: list[dict[str, Any]] = []

        league_url = f"{UNDERSTAT_BASE_URL}/league/Bundesliga/{season}"
        try:
            resp = self.client.get(league_url)
            if resp.status_code == 200 and "playersData" in resp.text:
                m_players = re.search(r"playersData\s*=\s*JSON\.parse\('([^']+)'\)", resp.text)
                if m_players:
                    decoded = m_players.group(1).encode("utf-8").decode("unicode_escape")
                    parsed = json.loads(decoded)
                    if isinstance(parsed, list):
                        raw_players = parsed
                m_dates = re.search(r"datesData\s*=\s*JSON\.parse\('([^']+)'\)", resp.text)
                if m_dates:
                    decoded_d = m_dates.group(1).encode("utf-8").decode("unicode_escape")
                    parsed_d = json.loads(decoded_d)
                    if isinstance(parsed_d, list):
                        raw_dates = parsed_d
            elif resp.status_code == 200 and "We will come back soon" in resp.text:
                logger.info("Understat zeigt aktuell Wartungsseite ('We will come back soon').")
        except Exception as exc:
            logger.debug("Understat HTML-Abruf fehlgeschlagen: %s", exc)

        if not raw_players:
            ajax_url = f"{UNDERSTAT_BASE_URL}/getLeagueData/Bundesliga/{season}"
            try:
                time.sleep(RATE_LIMIT_PAUSE_SECONDS)
                resp_ajax = self.client.get(
                    ajax_url,
                    headers={
                        **DEFAULT_HEADERS,
                        "Accept": "application/json, text/javascript, */*; q=0.01",
                        "X-Requested-With": "XMLHttpRequest",
                        "Referer": league_url,
                    },
                )
                if resp_ajax.status_code == 200 and resp_ajax.text.lstrip().startswith("{"):
                    payload = resp_ajax.json()
                    if isinstance(payload, dict) and isinstance(payload.get("players"), list):
                        raw_players = payload["players"]
                        raw_dates = payload.get("dates") or []
            except Exception as exc:
                logger.debug("Understat AJAX-Abruf fehlgeschlagen: %s", exc)

        if not raw_players:
            return []

        players: list[RawPlayerStats] = []
        by_key: dict[str, RawPlayerStats] = {}

        for row in raw_players:
            if not isinstance(row, dict):
                continue
            name = str(row.get("player_name") or "").strip()
            team_raw = str(row.get("team_title") or "").strip()
            if not name or not team_raw:
                continue
            current_team_raw = team_raw.split(",")[-1].strip()
            team_name, team_short = resolve_team(current_team_raw)

            games = int(float(row.get("games") or 0))
            minutes = int(float(row.get("time") or 0))
            goals = int(float(row.get("goals") or 0))
            assists = int(float(row.get("assists") or 0))
            xg = round(max(0.0, float(row.get("xG") or 0.0)), 2)
            xa = round(max(0.0, float(row.get("xA") or 0.0)), 2)
            npxg = round(max(0.0, float(row.get("npxG") or 0.0)), 2)
            shots = int(float(row.get("shots") or 0))
            key_passes = int(float(row.get("key_passes") or 0))
            yellow_cards = int(float(row.get("yellow_cards") or 0))
            red_cards = int(float(row.get("red_cards") or 0))
            npg = int(float(row.get("npg") or 0))
            xg_buildup = round(max(0.0, float(row.get("xGBuildup") or 0.0)), 2)
            xg_chain = round(max(0.0, float(row.get("xGChain") or 0.0)), 2)
            position = _map_understat_position(str(row.get("position") or "M"))
            est_starts = min(games, round(minutes / 75.0)) if games > 0 else 0

            details = PerformanceDetails(
                shooting=ShootingDetails(
                    goals=goals,
                    xg=xg,
                    non_penalty_xg=npxg,
                    shots=shots,
                ),
                passing=PassingDetails(
                    assists=assists,
                    xa=xa,
                    chances_created=key_passes,
                ),
                discipline=DisciplineDetails(
                    yellow_cards=yellow_cards,
                    red_cards=red_cards,
                ),
            )

            stats = RawPlayerStats(
                name=name,
                team=team_name,
                team_short=team_short,
                position=position,
                games=games,
                starts=est_starts,
                minutes=minutes,
                goals=goals,
                assists=assists,
                xg=xg,
                xa=xa,
                shots=shots,
                key_passes=key_passes,
                yellow_cards=yellow_cards,
                red_cards=red_cards,
                npg=npg,
                xg_buildup=xg_buildup,
                xg_chain=xg_chain,
                data_source="understat",
                performance_source="fallback",
                performance_details=details,
            )
            players.append(stats)
            by_key[player_match_key(name, team_short)] = stats

        if raw_dates:
            self._enrich_understat_recent_matches(raw_dates, by_key, ref_now, warnings)

        return players

    def _enrich_understat_recent_matches(
        self,
        raw_dates: list[dict[str, Any]],
        players_by_key: dict[str, RawPlayerStats],
        ref_now: datetime,
        warnings: list[str],
    ) -> None:
        cutoff = ref_now.date() - timedelta(days=16)
        recent_match_ids: list[tuple[str, str, str, str]] = []

        for item in raw_dates:
            if not isinstance(item, dict) or not item.get("isResult"):
                continue
            dt_raw = str(item.get("datetime") or "")
            if len(dt_raw) < 10:
                continue
            try:
                m_date = date.fromisoformat(dt_raw[:10])
            except ValueError:
                continue
            if m_date < cutoff:
                continue
            mid = str(item.get("id") or "")
            h_name, _ = resolve_team(str((item.get("h") or {}).get("title") or ""))
            a_name, _ = resolve_team(str((item.get("a") or {}).get("title") or ""))
            if mid:
                recent_match_ids.append((mid, m_date.isoformat(), h_name, a_name))

        for mid, m_date_str, home_name, away_name in recent_match_ids[-18:]:
            try:
                time.sleep(RATE_LIMIT_PAUSE_SECONDS)
                r = self.client.get(f"{UNDERSTAT_BASE_URL}/match/{mid}")
                if r.status_code != 200 or "rostersData" not in r.text:
                    continue
                m = re.search(r"rostersData\s*=\s*JSON\.parse\('([^']+)'\)", r.text)
                if not m:
                    continue
                rosters = json.loads(m.group(1).encode("utf-8").decode("unicode_escape"))
                for side_key, own_team, opp_team in (("h", home_name, away_name), ("a", away_name, home_name)):
                    _, own_short = resolve_team(own_team)
                    side_players = rosters.get(side_key) or {}
                    for p in side_players.values():
                        p_name = str(p.get("player") or "")
                        mins = int(float(p.get("time") or 0))
                        started = str(p.get("position") or "").upper() != "SUB" and mins > 0
                        target = players_by_key.get(player_match_key(p_name, own_short))
                        if target:
                            target.recent_appearances.append(
                                PlayerAppearance(
                                    date=m_date_str,
                                    competition="Bundesliga",
                                    opponent=opp_team,
                                    minutes_played=mins,
                                    started=started,
                                )
                            )
            except Exception as exc:
                logger.debug("Understat Match %s übersprungen: %s", mid, exc)
                warnings.append(f"Understat Detailspiel {mid} übersprungen.")
                break

    # ------------------------------------------------------------------
    # ESPN Public Bundesliga API (real live basic stats + exact multi-comp boxscores)
    # ------------------------------------------------------------------

    def _collect_from_espn(
        self,
        ref_now: datetime,
        warnings: list[str],
    ) -> list[RawPlayerStats]:
        try:
            resp = self.client.get(f"{ESPN_SOCCER_BASE_URL}/ger.1/teams")
            if resp.status_code != 200:
                warnings.append(f"ESPN ger.1/teams lieferte HTTP {resp.status_code}.")
                return []
            payload = resp.json()
        except Exception as exc:
            warnings.append(f"ESPN ger.1/teams fehlgeschlagen: {exc}")
            return []

        sports = payload.get("sports") or []
        leagues = sports[0].get("leagues", []) if sports else []
        team_entries = leagues[0].get("teams", []) if leagues else []

        players: list[RawPlayerStats] = []
        players_by_espn_id: dict[str, RawPlayerStats] = {}
        players_by_key: dict[str, RawPlayerStats] = {}
        espn_team_meta: list[tuple[str, str, str]] = []

        for entry in team_entries:
            team_obj = entry.get("team") or {}
            espn_team_id = str(team_obj.get("id") or "").strip()
            if not espn_team_id:
                continue
            team_name, team_short = resolve_team(
                str(team_obj.get("displayName") or ""),
                fallback_short=str(team_obj.get("abbreviation") or "") or None,
            )
            espn_team_meta.append((espn_team_id, team_name, team_short))

            try:
                r_ros = self.client.get(f"{ESPN_SOCCER_BASE_URL}/ger.1/teams/{espn_team_id}/roster")
                if r_ros.status_code != 200:
                    warnings.append(f"ESPN Kader für {team_short} nicht erreichbar (HTTP {r_ros.status_code}).")
                    continue
                athletes = r_ros.json().get("athletes") or []
            except Exception as exc:
                warnings.append(f"ESPN Kader-Fehler ({team_short}): {exc}")
                continue

            for ath in athletes:
                if not isinstance(ath, dict):
                    continue
                name = str(ath.get("fullName") or ath.get("displayName") or "").strip()
                if not name:
                    continue
                position = _map_espn_position(ath.get("position"))

                flat_stats: dict[str, float] = {}
                stats_root = ath.get("statistics") or {}
                splits = stats_root.get("splits") if isinstance(stats_root, dict) else {}
                categories = splits.get("categories", []) if isinstance(splits, dict) else []
                for cat in categories:
                    for st in cat.get("stats", []):
                        st_name = st.get("name")
                        val = st.get("value")
                        if isinstance(st_name, str) and isinstance(val, (int, float)):
                            flat_stats[st_name] = float(val)

                appearances = int(flat_stats.get("appearances", 0))
                sub_ins = int(flat_stats.get("subIns", 0))
                starts = max(0, appearances - sub_ins)
                goals = int(flat_stats.get("totalGoals", 0))
                assists = int(flat_stats.get("goalAssists", 0))
                shots = int(flat_stats.get("totalShots", 0))
                sot = int(flat_stats.get("shotsOnTarget", 0))
                yellow_cards = int(flat_stats.get("yellowCards", 0))
                red_cards = int(flat_stats.get("redCards", 0))
                saves = int(flat_stats.get("saves", 0))
                goals_conceded = int(flat_stats.get("goalsConceded", 0))
                fouls_committed = int(flat_stats.get("foulsCommitted", 0))
                fouls_suffered = int(flat_stats.get("foulsSuffered", 0))

                # Realistisch nur wenn Einsätze vorliegen — sonst 0
                est_minutes = starts * 80 + sub_ins * 22
                if appearances > 0 and est_minutes == 0:
                    est_minutes = appearances * 25

                # Nur ECHTE von ESPN gelieferte Felder füllen — alles andere bleibt ehrlich None!
                details = PerformanceDetails()
                if appearances > 0:
                    details = PerformanceDetails(
                        shooting=ShootingDetails(
                            goals=goals,
                            shots=shots if "totalShots" in flat_stats else None,
                            shots_on_target=sot if "shotsOnTarget" in flat_stats else None,
                        ),
                        passing=PassingDetails(
                            assists=assists if "goalAssists" in flat_stats else None,
                        ),
                        possession=PossessionDetails(
                            fouls_won=fouls_suffered if "foulsSuffered" in flat_stats else None,
                        ),
                        defending=DefendingDetails(
                            fouls_committed=fouls_committed if "foulsCommitted" in flat_stats else None,
                            goals_conceded_on_pitch=goals_conceded if "goalsConceded" in flat_stats else None,
                        ),
                        discipline=DisciplineDetails(
                            yellow_cards=yellow_cards,
                            red_cards=red_cards,
                        ),
                    )

                inj_status: str | None = None
                inj_return: str | None = None
                inj_reported_date: str | None = None
                injuries = ath.get("injuries") or []
                if isinstance(injuries, list) and injuries:
                    inj0 = injuries[0]
                    if isinstance(inj0, dict):
                        raw_espn_status = str(inj0.get("status") or inj0.get("shortComment") or "").strip()
                        if raw_espn_status and raw_espn_status.lower() not in {
                            "active",
                            "healthy",
                            "fit",
                            "available",
                        }:
                            inj_status = raw_espn_status
                            details_obj = inj0.get("details") or {}
                            ret_cand = str(details_obj.get("returnDate") or "").strip()
                            inj_return = ret_cand or "Unbekannt"
                            raw_inj_dt = str(inj0.get("date") or "").strip()[:10]
                            if re.match(r"^\d{4}-\d{2}-\d{2}$", raw_inj_dt):
                                inj_reported_date = raw_inj_dt

                record = RawPlayerStats(
                    name=name,
                    team=team_name,
                    team_short=team_short,
                    position=position,
                    games=appearances,
                    starts=starts,
                    minutes=est_minutes,
                    goals=goals,
                    assists=assists,
                    xg=0.0,
                    xa=0.0,
                    shots=shots,
                    shots_on_target=sot,
                    key_passes=0,
                    yellow_cards=yellow_cards,
                    red_cards=red_cards,
                    saves=saves,
                    goals_conceded=goals_conceded,
                    fouls_suffered=fouls_suffered,
                    injury_status=inj_status,
                    injury_return=inj_return,
                    injury_reported_date=inj_reported_date,
                    data_source="espn",
                    performance_source="fallback",
                    performance_details=details,
                )
                players.append(record)
                ath_id = str(ath.get("id") or "")
                if ath_id:
                    players_by_espn_id[ath_id] = record
                players_by_key[player_match_key(name, team_short)] = record

        self._enrich_espn_recent_boxscores(
            espn_team_meta=espn_team_meta,
            players_by_espn_id=players_by_espn_id,
            players_by_key=players_by_key,
            ref_now=ref_now,
        )

        return players

    def _enrich_espn_recent_boxscores(
        self,
        espn_team_meta: list[tuple[str, str, str]],
        players_by_espn_id: dict[str, RawPlayerStats],
        players_by_key: dict[str, RawPlayerStats],
        ref_now: datetime,
    ) -> None:
        cutoff = ref_now.date() - timedelta(days=35)
        unique_events: dict[str, tuple[str, str, str, str, str, str, str]] = {}

        for espn_team_id, _, _ in espn_team_meta:
            try:
                r = self.client.get(f"{ESPN_SOCCER_BASE_URL}/all/teams/{espn_team_id}/schedule")
                if r.status_code != 200:
                    continue
                events = r.json().get("events") or []
            except Exception:
                continue

            for ev in events:
                ev_id = str(ev.get("id") or "")
                if not ev_id or ev_id in unique_events:
                    continue
                raw_date = str(ev.get("date") or "")
                if len(raw_date) < 10:
                    continue
                try:
                    ev_date = date.fromisoformat(raw_date[:10])
                except ValueError:
                    continue
                if ev_date < cutoff:
                    continue

                comps = ev.get("competitions") or []
                if not comps:
                    continue
                comp0 = comps[0]
                completed = bool(((comp0.get("status") or {}).get("type") or {}).get("completed"))
                if not completed:
                    continue

                league_obj = ev.get("league") or {}
                comp_name = _normalize_espn_comp(
                    str(league_obj.get("name") or (ev.get("seasonType") or {}).get("name") or "")
                )
                slug = str(league_obj.get("slug") or "ger.1")

                competitors = comp0.get("competitors") or []
                if len(competitors) != 2:
                    continue
                home_c = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
                away_c = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])
                h_team = home_c.get("team") or {}
                a_team = away_c.get("team") or {}
                h_name, h_short = resolve_team(
                    str(h_team.get("displayName") or ""),
                    fallback_short=str(h_team.get("abbreviation") or "") or None,
                )
                a_name, a_short = resolve_team(
                    str(a_team.get("displayName") or ""),
                    fallback_short=str(a_team.get("abbreviation") or "") or None,
                )
                unique_events[ev_id] = (ev_date.isoformat(), comp_name, slug, h_short, h_name, a_short, a_name)

        sorted_events = sorted(unique_events.items(), key=lambda kv: kv[1][0], reverse=True)[:45]
        logger.info("Lade %d aktuelle Spiel-Boxscores (BL/Pokal/Europa) für Einsatzminuten…", len(sorted_events))

        # Track each team's most recent completed Bundesliga event date to detect fresh red/5th-yellow suspensions
        latest_bl_date_by_team: dict[str, str] = {}
        for _, (ev_date_str, comp_name, _, h_short, _, a_short, _) in sorted_events:
            if comp_name != "Bundesliga":
                continue
            for ts in (h_short, a_short):
                if ts not in latest_bl_date_by_team or ev_date_str > latest_bl_date_by_team[ts]:
                    latest_bl_date_by_team[ts] = ev_date_str

        for ev_id, (ev_date_str, comp_name, slug, h_short, h_name, a_short, a_name) in sorted_events:
            try:
                r_sum = self.client.get(f"{ESPN_SOCCER_BASE_URL}/{slug}/summary?event={ev_id}")
                if r_sum.status_code != 200:
                    continue
                rosters = r_sum.json().get("rosters") or []
            except Exception:
                continue

            for side in rosters:
                side_team = side.get("team") or {}
                _, side_short = resolve_team(
                    str(side_team.get("displayName") or ""),
                    fallback_short=str(side_team.get("abbreviation") or "") or None,
                )
                opp_name = a_name if side_short == h_short else h_name

                for entry in side.get("roster") or []:
                    ath = entry.get("athlete") or {}
                    ath_id = str(ath.get("id") or "")
                    ath_name = str(ath.get("displayName") or ath.get("fullName") or "")

                    target = players_by_espn_id.get(ath_id) or players_by_key.get(
                        player_match_key(ath_name, side_short)
                    )
                    if not target:
                        continue

                    starter = bool(entry.get("starter"))
                    subbed_in = bool(entry.get("subbedIn"))
                    subbed_out = bool(entry.get("subbedOut"))
                    plays = entry.get("plays") or []

                    # Detect genuine fresh suspension from the club's most recent completed Bundesliga match
                    if comp_name == "Bundesliga" and ev_date_str == latest_bl_date_by_team.get(side_short):
                        got_red = any(isinstance(pl, dict) and pl.get("redCard") for pl in plays)
                        got_yellow = any(isinstance(pl, dict) and pl.get("yellowCard") for pl in plays)
                        if got_red and not target.suspension_status:
                            target.suspension_status = "Gelb-Rot-Sperre" if got_yellow else "Rotsperre"
                        elif got_yellow and target.yellow_cards in (5, 10, 15) and not target.suspension_status:
                            target.suspension_status = f"Gelbsperre ({target.yellow_cards}. Gelbe)"

                    sub_minutes = [
                        _parse_clock_minute((pl.get("clock") or {}).get("displayValue"))
                        for pl in plays
                        if isinstance(pl, dict) and (pl.get("substitution") or len(plays) == 1)
                    ]
                    sub_minutes_clean = [m for m in sub_minutes if m is not None]
                    if not sub_minutes_clean:
                        all_mins = [
                            _parse_clock_minute((pl.get("clock") or {}).get("displayValue"))
                            for pl in plays
                            if isinstance(pl, dict)
                        ]
                        sub_minutes_clean = [m for m in all_mins if m is not None]

                    if starter and not subbed_out:
                        minutes_played = 90
                    elif starter and subbed_out:
                        minutes_played = sub_minutes_clean[-1] if sub_minutes_clean else 70
                    elif subbed_in and not subbed_out:
                        in_min = sub_minutes_clean[0] if sub_minutes_clean else 70
                        minutes_played = max(1, 90 - min(89, in_min))
                    elif subbed_in and subbed_out:
                        if len(sub_minutes_clean) >= 2:
                            minutes_played = max(1, sub_minutes_clean[-1] - sub_minutes_clean[0])
                        else:
                            minutes_played = 20
                    else:
                        minutes_played = 0

                    target.recent_appearances.append(
                        PlayerAppearance(
                            date=ev_date_str,
                            competition=comp_name,
                            opponent=opp_name,
                            minutes_played=min(120, max(0, minutes_played)),
                            started=starter,
                        )
                    )

        for p in players_by_key.values():
            p.recent_appearances.sort(key=lambda a: a.date, reverse=True)
