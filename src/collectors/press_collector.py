"""
German Bundesliga RSS news, relevant article-body & YouTube press-conference collector.

Features (100 % free, zero API keys required):
1. Loads recent articles (last 7 days) from verified German Bundesliga RSS feeds.
2. Tags articles per club using official names, aliases, nicknames/cities, AND player names.
3. Fetches short clean body text (first 1,500 chars via BeautifulSoup, max 40 articles, 5 s timeout)
   for relevant scouting articles (PK, Training, Verletzung, Sperre, Startelf, Rotation, etc.).
4. Queries official club YouTube RSS feeds (all active Bundesliga clubs, last 6 days) to find
   matchday press conferences and fetches German transcripts via `youtube-transcript-api`
   (graceful warning fallback on any cloud IP block or missing subtitles).
5. Bundles all collected articles & PK transcripts cleanly per Bundesliga club.
"""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import feedparser
import httpx
from bs4 import BeautifulSoup

from src.config import (
    BUNDESLIGA_CLUBS,
    CLUB_BY_SHORT,
    CLUB_NICKNAMES,
    CLUB_YOUTUBE_CHANNELS,
    DEFAULT_HEADERS,
    HTTP_TIMEOUT_SECONDS,
    RSS_FEEDS,
)
from src.models import NewsArticle, RawPlayerStats
from src.utils.matching import extract_surname, normalize_ascii_simple, normalize_name

logger = logging.getLogger(__name__)

_PK_TITLE_PATTERN = re.compile(
    r"(?:\bpk\b|pressekonferenz|vor dem spiel|vor\s*#|press\s+conference|spieltags-?pk|trainer-?pk|pre-?match)",
    re.IGNORECASE,
)

_RELEVANT_ARTICLE_RE = re.compile(
    r"\b(?:pk|pressekonferenz|training\w*|verletzt\w*|ausfall|fällt\s+aus|gesperrt|sperre|"
    r"startelf|rotation|kader|trainer|fraglich|comeback|zurück|angeschlagen|pause|aufstellung|"
    r"bank|muskel\w*|knie\w*|oberschenkel\w*|einsatz\w*|fit|gesund|geschont|elf|stammplatz|"
    r"gelbsperre|rotsperre|kris\w*|lobt|kritik|wechsel|transfer|vertrag|verlängert|stürmer|torwart)\b",
    re.IGNORECASE,
)

_AMBIGUOUS_SURNAMES = {
    "koch",
    "jung",
    "stark",
    "gross",
    "brandt",
    "wolf",
    "bauer",
    "weiss",
    "klein",
    "lange",
    "baum",
    "meier",
    "mayer",
    "mueller",
    "schmidt",
    "becker",
    "weber",
    "wagner",
    "fischer",
    "keller",
    "krause",
    "kurz",
    "roth",
    "beck",
    "horn",
    "link",
    "frei",
    "sauer",
    "franke",
}

_MAX_ARTICLE_BODY_FETCHES = 40
_MAX_ARTICLE_BODY_CHARS = 1500
_MAX_PK_TRANSCRIPT_CHARS = 6500

# Precompiled per-club alias & nickname patterns for fast, accurate club matching
_CLUB_MATCH_PATTERNS: dict[str, list[re.Pattern[str]]] = {}
for _club in BUNDESLIGA_CLUBS:
    _terms = {
        normalize_name(_club.canonical_name),
        normalize_ascii_simple(_club.canonical_name),
        normalize_name(_club.short_code),
    }
    for _alias in _club.aliases:
        _terms.add(normalize_name(_alias))
        _terms.add(normalize_ascii_simple(_alias))
    for _nick in CLUB_NICKNAMES.get(_club.short_code, ()):
        _terms.add(normalize_name(_nick))
        _terms.add(normalize_ascii_simple(_nick))

    _patterns: list[re.Pattern[str]] = []
    for _term in sorted(_terms, key=len, reverse=True):
        if len(_term) < 3:
            continue
        # Avoid ambiguous short 3-letter non-club words (e.g. "bar", "ein", "mai", "uni")
        if _term in {"mai", "uni", "aug", "fra", "dor", "bay", "mun", "lev", "lei", "stu", "fre", "bre", "hof", "wol", "pad", "hei", "pau", "kie"}:
            continue
        _patterns.append(re.compile(rf"\b{re.escape(_term)}\b"))
    _CLUB_MATCH_PATTERNS[_club.short_code] = _patterns


@dataclass
class PressBundle:
    articles: list[NewsArticle] = field(default_factory=list)
    articles_by_team: dict[str, list[NewsArticle]] = field(default_factory=dict)
    rss_article_count: int = 0
    article_bodies_fetched: int = 0
    youtube_pk_videos_found: int = 0
    youtube_pk_transcripts_loaded: int = 0
    warnings: list[str] = field(default_factory=list)


def _strip_html(raw_html: str) -> str:
    if not raw_html:
        return ""
    if "<" not in raw_html:
        return re.sub(r"\s+", " ", raw_html).strip()
    text = BeautifulSoup(raw_html, "html.parser").get_text(" ", strip=True)
    return re.sub(r"\s+", " ", text).strip()


def extract_clean_article_text(raw_html: str, max_chars: int = _MAX_ARTICLE_BODY_CHARS) -> str:
    """Extract main readable German article prose via BeautifulSoup without nav/footer boilerplate."""
    if not raw_html:
        return ""
    soup = BeautifulSoup(raw_html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript", "iframe", "svg"]):
        tag.decompose()

    container = soup.find("article") or soup.find("main") or soup.body or soup
    paragraphs: list[str] = []
    seen_p: set[str] = set()
    for p in container.find_all("p"):
        txt = re.sub(r"\s+", " ", p.get_text(" ", strip=True)).strip()
        if len(txt) < 35:
            continue
        # Skip common cookie/newsletter/copyright boilerplate
        low = txt.lower()
        if any(
            junk in low
            for junk in (
                "cookie",
                "datenschutz",
                "impressum",
                "newsletter",
                "anzeige",
                "werbung",
                "jetzt abonnieren",
                "alle rechte vorbehalten",
                "push-benachrichtigung",
            )
        ):
            continue
        norm_p = normalize_name(txt[:80])
        if norm_p in seen_p:
            continue
        seen_p.add(norm_p)
        paragraphs.append(txt)
        if sum(len(x) for x in paragraphs) >= max_chars + 250:
            break

    joined = " ".join(paragraphs).strip()
    if len(joined) > max_chars:
        joined = joined[:max_chars].rsplit(" ", 1)[0].rstrip() + "…"
    return joined


def detect_mentioned_clubs(
    text: str,
    active_team_shorts: set[str] | None = None,
) -> list[str]:
    """Return sorted list of Bundesliga `team_short` codes mentioned via name, alias, city, or nickname."""
    if not text:
        return []
    text_norm = normalize_name(text)
    text_simple = normalize_ascii_simple(text)
    candidate_shorts = sorted(active_team_shorts) if active_team_shorts else sorted(_CLUB_MATCH_PATTERNS.keys())

    hits: list[str] = []
    for short in candidate_shorts:
        patterns = _CLUB_MATCH_PATTERNS.get(short) or []
        for pat in patterns:
            if pat.search(text_norm) or pat.search(text_simple):
                hits.append(short)
                break
    return hits


def group_articles_by_team(
    articles: list[NewsArticle],
    players: list[RawPlayerStats] | None = None,
    active_team_shorts: set[str] | None = None,
) -> dict[str, list[NewsArticle]]:
    """
    Bundle collected RSS news & YouTube PK transcripts cleanly per Bundesliga club (`team_short`),
    matching by explicit club tags, club names/nicknames, AND mentioned player names.
    """
    by_team: dict[str, list[NewsArticle]] = {}

    # Precompute fast player name -> team_short index for secondary club tagging
    full_name_index: list[tuple[str, str, str]] = []
    surname_index: list[tuple[re.Pattern[str], str]] = []
    if players:
        seen_surnames: dict[str, set[str]] = {}
        for p in players:
            fn_g = normalize_name(p.name)
            fn_s = normalize_ascii_simple(p.name)
            if len(fn_g) >= 5:
                full_name_index.append((fn_g, fn_s, p.team_short))
            sur = extract_surname(p.name)
            if len(sur) >= 5 and sur not in _AMBIGUOUS_SURNAMES:
                seen_surnames.setdefault(sur, set()).add(p.team_short)
        # Only use unambiguous unique surnames across the league for club attribution
        for sur, teams in seen_surnames.items():
            if len(teams) == 1:
                only_team = next(iter(teams))
                surname_index.append((re.compile(rf"\b{re.escape(sur)}\b"), only_team))

    for art in articles:
        clubs: set[str] = set()
        if art.team_short_hint:
            clubs.add(art.team_short_hint)
        clubs.update(art.team_short_hints)

        combined = f"{art.title}. {art.summary}"
        if not art.is_press_conference or not clubs:
            clubs.update(detect_mentioned_clubs(combined, active_team_shorts=active_team_shorts))

        if players and not art.is_press_conference:
            text_norm = normalize_name(combined)
            text_simple = normalize_ascii_simple(combined)
            for fn_g, fn_s, ts in full_name_index:
                if fn_g in text_norm or fn_s in text_simple:
                    clubs.add(ts)
            for pat, ts in surname_index:
                if pat.search(text_norm):
                    clubs.add(ts)

        if active_team_shorts:
            clubs = {c for c in clubs if c in active_team_shorts}

        art.team_short_hints = sorted(clubs)
        if not art.team_short_hint and len(art.team_short_hints) == 1:
            art.team_short_hint = art.team_short_hints[0]

        for ts in art.team_short_hints:
            by_team.setdefault(ts, []).append(art)

    for ts in by_team:
        by_team[ts].sort(key=lambda a: (a.date, 1 if a.is_press_conference else 0), reverse=True)

    return by_team


def _parse_entry_date(entry: Any, fallback_date: str) -> datetime | None:
    for field_name in ("published", "updated", "created"):
        val = entry.get(field_name)
        if not val:
            continue
        try:
            dt = parsedate_to_datetime(str(val))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except Exception:
            try:
                iso = str(val).strip().replace("Z", "+00:00")
                dt = datetime.fromisoformat(iso)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt.astimezone(timezone.utc)
            except Exception:
                continue

    struct = entry.get("published_parsed") or entry.get("updated_parsed")
    if struct:
        try:
            return datetime(*struct[:6], tzinfo=timezone.utc)
        except Exception:
            pass

    try:
        return datetime.fromisoformat(fallback_date).replace(tzinfo=timezone.utc)
    except ValueError:
        return None


class PressCollector:
    """Collects Bundesliga RSS news (last 7 days), short article texts, and YouTube PK transcripts."""

    def __init__(
        self,
        client: httpx.Client | None = None,
        enable_youtube_pk: bool = True,
        fetch_article_bodies: bool = True,
    ) -> None:
        self._owns_client = client is None
        self.enable_youtube_pk = enable_youtube_pk
        self.fetch_article_bodies = fetch_article_bodies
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
        days_back: int = 7,
        now_utc: datetime | None = None,
        active_team_shorts: set[str] | None = None,
        players: list[RawPlayerStats] | None = None,
    ) -> PressBundle:
        ref_now = now_utc or datetime.now(timezone.utc)
        cutoff = ref_now - timedelta(days=days_back)
        articles: list[NewsArticle] = []
        warnings: list[str] = []
        seen_titles: set[str] = set()

        # 1. German Bundesliga RSS Feeds
        for source_name, url in RSS_FEEDS:
            try:
                resp = self.client.get(url, timeout=12.0)
                if resp.status_code != 200:
                    warnings.append(f"RSS-Feed {source_name} ({url}) lieferte HTTP {resp.status_code}.")
                    continue
                parsed = feedparser.parse(resp.text)
                for entry in parsed.entries:
                    title = _strip_html(str(entry.get("title") or ""))
                    if not title:
                        continue
                    norm_title = normalize_name(title)
                    if norm_title in seen_titles:
                        continue

                    pub_dt = _parse_entry_date(entry, ref_now.date().isoformat())
                    if pub_dt and pub_dt < cutoff:
                        continue

                    summary_raw = str(entry.get("summary") or entry.get("description") or "")
                    summary = _strip_html(summary_raw)
                    combined = f"{title}. {summary}"
                    club_hints = detect_mentioned_clubs(combined, active_team_shorts=active_team_shorts)

                    seen_titles.add(norm_title)
                    articles.append(
                        NewsArticle(
                            date=(pub_dt.date() if pub_dt else ref_now.date()).isoformat(),
                            source=source_name,
                            title=title,
                            summary=summary[:650],
                            url=str(entry.get("link") or ""),
                            team_short_hint=club_hints[0] if len(club_hints) == 1 else None,
                            team_short_hints=club_hints,
                            is_press_conference=bool(_PK_TITLE_PATTERN.search(title)),
                        )
                    )
            except Exception as exc:
                warnings.append(f"RSS-Feed {source_name} fehlgeschlagen: {exc}")

        rss_count = len(articles)

        # 2. Fetch short clean main text (first 1,500 chars) for up to 40 relevant Bundesliga articles
        bodies_fetched = 0
        if self.fetch_article_bodies and articles:
            bodies_fetched = self._enrich_relevant_article_bodies(articles, active_team_shorts)

        # 3. Official Club YouTube Press Conference Transcripts (last 6 days, all active Bundesliga clubs)
        yt_videos_found = 0
        yt_transcripts_loaded = 0
        if self.enable_youtube_pk:
            pk_articles, yt_videos_found, yt_transcripts_loaded, yt_warnings = (
                self._collect_youtube_press_conferences(
                    ref_now=ref_now,
                    active_team_shorts=active_team_shorts,
                )
            )
            warnings.extend(yt_warnings)
            for item in pk_articles:
                norm_title = normalize_name(item.title)
                if norm_title not in seen_titles:
                    seen_titles.add(norm_title)
                    articles.append(item)

        articles.sort(key=lambda a: a.date, reverse=True)
        articles_by_team = group_articles_by_team(
            articles=articles,
            players=players,
            active_team_shorts=active_team_shorts,
        )

        logger.info(
            "Presse-Collector: %d RSS-Artikel (%d Volltexte geladen), %d YouTube-PKs gefunden (%d Transkripte), "
            "gebündelt auf %d Vereine.",
            rss_count,
            bodies_fetched,
            yt_videos_found,
            yt_transcripts_loaded,
            len(articles_by_team),
        )

        return PressBundle(
            articles=articles,
            articles_by_team=articles_by_team,
            rss_article_count=rss_count,
            article_bodies_fetched=bodies_fetched,
            youtube_pk_videos_found=yt_videos_found,
            youtube_pk_transcripts_loaded=yt_transcripts_loaded,
            warnings=warnings,
        )

    def _enrich_relevant_article_bodies(
        self,
        articles: list[NewsArticle],
        active_team_shorts: set[str] | None,
    ) -> int:
        """Concurrently fetch short clean prose (max 1,500 chars) for top relevant scouting articles."""
        candidates: list[NewsArticle] = []
        for art in articles:
            if not art.url or not art.url.startswith(("http://", "https://")):
                continue
            combined = f"{art.title}. {art.summary}"
            has_keywords = bool(_RELEVANT_ARTICLE_RE.search(combined))
            has_club = len(art.team_short_hints) > 0
            if has_keywords and (has_club or art.source in {"Kicker", "Sportschau", "Transfermarkt"}):
                candidates.append(art)

        # Prioritize newest articles that already mention an active club
        candidates.sort(
            key=lambda a: (1 if a.team_short_hints else 0, a.date),
            reverse=True,
        )
        targets = candidates[:_MAX_ARTICLE_BODY_FETCHES]
        if not targets:
            return 0

        def _fetch_one(url: str) -> str:
            try:
                r = httpx.get(url, timeout=5.0, follow_redirects=True, headers=DEFAULT_HEADERS)
                if r.status_code != 200:
                    return ""
                return extract_clean_article_text(r.text, max_chars=_MAX_ARTICLE_BODY_CHARS)
            except Exception:
                return ""

        fetched_ok = 0
        with ThreadPoolExecutor(max_workers=5) as pool:
            futures = {pool.submit(_fetch_one, art.url): art for art in targets}
            for fut in as_completed(futures):
                art = futures[fut]
                try:
                    body = fut.result()
                except Exception:
                    body = ""
                if not body:
                    continue
                fetched_ok += 1
                if art.summary and normalize_name(art.summary[:50]) not in normalize_name(body[:180]):
                    art.summary = f"{art.summary} {body}"[: _MAX_ARTICLE_BODY_CHARS + 300]
                else:
                    art.summary = body[:_MAX_ARTICLE_BODY_CHARS]
                # Refresh club hints now that we have the full body text
                extra_clubs = detect_mentioned_clubs(
                    f"{art.title}. {art.summary}",
                    active_team_shorts=active_team_shorts,
                )
                merged_clubs = sorted(set(art.team_short_hints) | set(extra_clubs))
                art.team_short_hints = merged_clubs
                if not art.team_short_hint and len(merged_clubs) == 1:
                    art.team_short_hint = merged_clubs[0]

        return fetched_ok

    def _collect_youtube_press_conferences(
        self,
        ref_now: datetime,
        active_team_shorts: set[str] | None = None,
    ) -> tuple[list[NewsArticle], int, int, list[str]]:
        warnings: list[str] = []
        try:
            from youtube_transcript_api import YouTubeTranscriptApi
        except ImportError:
            warnings.append("youtube-transcript-api nicht installiert — YouTube-PKs übersprungen.")
            return [], 0, 0, warnings

        cutoff = ref_now - timedelta(days=6)
        channels_to_check = (
            {k: v for k, v in CLUB_YOUTUBE_CHANNELS.items() if k in active_team_shorts}
            if active_team_shorts
            else dict(CLUB_YOUTUBE_CHANNELS)
        )

        # 1. Fetch official YouTube RSS feeds concurrently for all active clubs
        def _fetch_channel_pk(team_short: str, channel_id: str) -> tuple[str, str, str, str] | None:
            feed_url = f"https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"
            try:
                resp = httpx.get(feed_url, timeout=6.0, follow_redirects=True, headers=DEFAULT_HEADERS)
                if resp.status_code != 200:
                    return None
                parsed = feedparser.parse(resp.text)
            except Exception:
                return None

            for entry in parsed.entries[:8]:
                title = str(entry.get("title") or "").strip()
                if not title or not _PK_TITLE_PATTERN.search(title):
                    continue
                pub_dt = _parse_entry_date(entry, ref_now.date().isoformat())
                if pub_dt and pub_dt < cutoff:
                    continue

                video_id = str(entry.get("yt_videoid") or "").strip()
                if not video_id:
                    link = str(entry.get("link") or "")
                    m = re.search(r"v=([A-Za-z0-9_-]{11})", link)
                    video_id = m.group(1) if m else ""
                if not video_id:
                    continue

                pub_date_str = (pub_dt.date() if pub_dt else ref_now.date()).isoformat()
                return team_short, video_id, title, pub_date_str
            return None

        pk_candidates: list[tuple[str, str, str, str]] = []
        with ThreadPoolExecutor(max_workers=5) as pool:
            futures = {
                pool.submit(_fetch_channel_pk, ts, cid): ts
                for ts, cid in channels_to_check.items()
            }
            for fut in as_completed(futures):
                try:
                    hit = fut.result()
                    if hit:
                        pk_candidates.append(hit)
                except Exception:
                    continue

        videos_found = len(pk_candidates)
        collected: list[NewsArticle] = []
        blocked_count = 0

        # 2. Fetch German transcripts (polite sequential loop with fast-fail on IP block)
        ip_blocked = False
        for idx, (team_short, video_id, title, pub_date_str) in enumerate(pk_candidates):
            if ip_blocked:
                blocked_count += 1
                continue
            transcript_text, err_msg = self._fetch_youtube_transcript(YouTubeTranscriptApi, video_id)
            if not transcript_text:
                blocked_count += 1
                if err_msg:
                    logger.warning(
                        "YouTube-PK Transkript für %s (%s) nicht verfügbar: %s",
                        team_short,
                        video_id,
                        err_msg.splitlines()[0] if err_msg else "",
                    )
                    if "blocking requests" in err_msg.lower() or "ipblocked" in err_msg.lower() or "requestblocked" in err_msg.lower():
                        logger.warning(
                            "YouTube IP-Block erkannt — überspringe restliche %d PK-Transkripte und nutze RSS-Fallback.",
                            len(pk_candidates) - idx - 1,
                        )
                        ip_blocked = True
                continue

            club = CLUB_BY_SHORT.get(team_short)
            club_label = club.canonical_name if club else team_short
            collected.append(
                NewsArticle(
                    date=pub_date_str,
                    source=f"Vereins-PK ({club_label})",
                    title=title,
                    summary=transcript_text[:_MAX_PK_TRANSCRIPT_CHARS],
                    url=f"https://www.youtube.com/watch?v={video_id}",
                    team_short_hint=team_short,
                    team_short_hints=[team_short],
                    is_press_conference=True,
                )
            )

        if blocked_count > 0:
            warnings.append(
                f"YouTube-PK: {len(collected)}/{videos_found} Transkripte geladen "
                f"({blocked_count} ohne deutsche Untertitel oder blockiert — RSS-Fallback aktiv)."
            )

        return collected, videos_found, len(collected), warnings

    def _fetch_youtube_transcript(self, api_cls: Any, video_id: str) -> tuple[str, str | None]:
        """Fetch German transcript (manual or auto-generated) safely across youtube-transcript-api versions."""
        try:
            if hasattr(api_cls, "get_transcript"):
                segments = api_cls.get_transcript(video_id, languages=["de", "de-DE"])
                text = " ".join(str(seg.get("text", "")) for seg in segments)
                return re.sub(r"\s+", " ", text).strip(), None

            api = api_cls()
            try:
                fetched = api.fetch(video_id, languages=["de", "de-DE"])
                text = " ".join(str(getattr(seg, "text", "")) for seg in fetched)
                return re.sub(r"\s+", " ", text).strip(), None
            except Exception:
                # Try explicit transcript list (includes auto-generated German captions)
                if hasattr(api, "list"):
                    t_list = api.list(video_id)
                    transcript = t_list.find_transcript(["de", "de-DE"])
                    fetched = transcript.fetch()
                    text = " ".join(str(getattr(seg, "text", "")) for seg in fetched)
                    return re.sub(r"\s+", " ", text).strip(), None
                raise
        except Exception as exc:
            return "", str(exc)[:140]
