"""German Bundesliga RSS news & optional YouTube club press conference collector."""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import feedparser
import httpx
from bs4 import BeautifulSoup

from src.config import (
    CLUB_YOUTUBE_CHANNELS,
    DEFAULT_HEADERS,
    HTTP_TIMEOUT_SECONDS,
    RSS_FEEDS,
)
from src.models import NewsArticle
from src.utils.matching import normalize_name

logger = logging.getLogger(__name__)

_PK_TITLE_PATTERN = re.compile(
    r"\b(?:pk|pressekonferenz|vor dem spiel|pre-match|matchday|spieltags-pk|trainer-pk)\b",
    re.IGNORECASE,
)


def _strip_html(raw_html: str) -> str:
    if not raw_html:
        return ""
    if "<" not in raw_html:
        return re.sub(r"\s+", " ", raw_html).strip()
    text = BeautifulSoup(raw_html, "html.parser").get_text(" ", strip=True)
    return re.sub(r"\s+", " ", text).strip()


def _parse_entry_date(entry: Any, fallback_date: str) -> datetime | None:
    for field in ("published", "updated", "created"):
        val = entry.get(field)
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
    """Collects Bundesliga RSS news (last 7 days) and optional YouTube PK transcripts."""

    def __init__(
        self,
        client: httpx.Client | None = None,
        enable_youtube_pk: bool = True,
    ) -> None:
        self._owns_client = client is None
        self.enable_youtube_pk = enable_youtube_pk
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
    ) -> tuple[list[NewsArticle], list[str]]:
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
                    seen_titles.add(norm_title)
                    articles.append(
                        NewsArticle(
                            date=(pub_dt.date() if pub_dt else ref_now.date()).isoformat(),
                            source=source_name,
                            title=title,
                            summary=summary[:500],
                            url=str(entry.get("link") or ""),
                            is_press_conference=bool(_PK_TITLE_PATTERN.search(title)),
                        )
                    )
            except Exception as exc:
                warnings.append(f"RSS-Feed {source_name} fehlgeschlagen: {exc}")

        # 2. Optional YouTube Official Club Press Conference Transcripts (last 5 days)
        if self.enable_youtube_pk:
            pk_articles = self._collect_youtube_press_conferences(ref_now)
            for item in pk_articles:
                norm_title = normalize_name(item.title)
                if norm_title not in seen_titles:
                    seen_titles.add(norm_title)
                    articles.append(item)

        articles.sort(key=lambda a: a.date, reverse=True)
        logger.info("Presse-Collector: %d aktuelle Bundesliga-Meldungen/PKs gesammelt.", len(articles))
        return articles, warnings

    def _collect_youtube_press_conferences(self, ref_now: datetime) -> list[NewsArticle]:
        try:
            from youtube_transcript_api import YouTubeTranscriptApi
        except ImportError:
            return []

        cutoff = ref_now - timedelta(days=5)
        collected: list[NewsArticle] = []
        max_transcripts = 6  # Keep runtime fast and polite

        for team_short, channel_id in CLUB_YOUTUBE_CHANNELS.items():
            if len(collected) >= max_transcripts:
                break
            feed_url = f"https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"
            try:
                resp = self.client.get(feed_url, timeout=6.0)
                if resp.status_code != 200:
                    continue
                parsed = feedparser.parse(resp.text)
            except Exception:
                continue

            for entry in parsed.entries[:5]:
                title = str(entry.get("title") or "").strip()
                if not title or not _PK_TITLE_PATTERN.search(title):
                    continue
                pub_dt = _parse_entry_date(entry, ref_now.date().isoformat())
                if pub_dt and pub_dt < cutoff:
                    continue

                video_id = str(entry.get("yt_videoid") or "")
                if not video_id:
                    link = str(entry.get("link") or "")
                    m = re.search(r"v=([A-Za-z0-9_-]{11})", link)
                    video_id = m.group(1) if m else ""
                if not video_id:
                    continue

                transcript_text = self._fetch_youtube_transcript(YouTubeTranscriptApi, video_id)
                if not transcript_text:
                    continue

                collected.append(
                    NewsArticle(
                        date=(pub_dt.date() if pub_dt else ref_now.date()).isoformat(),
                        source="Vereins-PK",
                        title=title,
                        summary=transcript_text[:2400],
                        url=f"https://www.youtube.com/watch?v={video_id}",
                        team_short_hint=team_short,
                        is_press_conference=True,
                    )
                )
                break  # Max 1 latest PK per club

        return collected

    def _fetch_youtube_transcript(self, api_cls: Any, video_id: str) -> str:
        try:
            # youtube-transcript-api >= 1.0 uses instance .fetch()
            if hasattr(api_cls, "get_transcript"):
                segments = api_cls.get_transcript(video_id, languages=["de", "de-DE"])
                return " ".join(str(seg.get("text", "")) for seg in segments).strip()
            api = api_cls()
            fetched = api.fetch(video_id, languages=["de", "de-DE"])
            return " ".join(str(getattr(seg, "text", "")) for seg in fetched).strip()
        except Exception:
            return ""
