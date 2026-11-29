"""YouTube channel discovery adapter using YouTube Data API v3 with search fallback."""

from __future__ import annotations

import logging
import re
from urllib.parse import urlparse

import httpx

from app.platforms.base import BasePlatformAdapter
from app.platforms.search_backend import SearchBackend, SearchBackendError
from app.schemas import ParsedQuery, PlatformName, RawCandidate

logger = logging.getLogger(__name__)

_CHANNEL_URL_RE = re.compile(
    r"^/(@[^/?#]+|c/[^/?#]+|channel/[^/?#]+)", re.IGNORECASE
)


def _extract_channel_url_and_handle(url: str) -> tuple[str, str] | None:
    """Validate a YouTube channel URL and return (canonical_url, handle)."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return None
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if host != "youtube.com":
        return None
    match = _CHANNEL_URL_RE.match(parsed.path)
    if not match:
        return None
    slug = match.group(1).strip("/")
    return f"https://www.youtube.com/{slug}", slug


def _extract_display_name(title: str) -> str | None:
    """Strip trailing YouTube suffix from a search result title."""
    cleaned = title.strip()
    if not cleaned:
        return None
    for suffix in (" - YouTube", " | YouTube"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)].strip()
    return cleaned or None


class YouTubeAdapter(BasePlatformAdapter):
    """Discovers YouTube creator and organization channels."""

    platform_name: PlatformName = "YouTube"
    SEARCH_ENDPOINT = "https://www.googleapis.com/youtube/v3/search"
    CHANNELS_ENDPOINT = "https://www.googleapis.com/youtube/v3/channels"

    def __init__(self, youtube_api_key: str = "", timeout_seconds: float = 10.0) -> None:
        self._api_key = youtube_api_key.strip()
        self._timeout = timeout_seconds

    async def discover(
        self,
        parsed_query: ParsedQuery,
        search_backend: SearchBackend,
        max_results: int = 5,
    ) -> list[RawCandidate]:
        """Query YouTube Data API v3 if configured; fall back to web search on error."""
        if self._api_key:
            api_candidates = await self._discover_via_api(parsed_query, max_results)
            if api_candidates is not None:
                return api_candidates

        return await self._discover_via_search_backend(
            parsed_query, search_backend, max_results
        )

    async def _discover_via_api(
        self,
        parsed_query: ParsedQuery,
        max_results: int,
    ) -> list[RawCandidate] | None:
        """Query YouTube search.list then channels.list; return None on HTTP/quota error."""
        city_or_country = (
            parsed_query.location.city
            or parsed_query.location.country
            or parsed_query.location.state
            or ""
        )
        query_str = " ".join(
            part for part in (parsed_query.interest.strip(), city_or_country.strip()) if part
        )
        capped = max(1, min(max_results, 10))

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                search_resp = await client.get(
                    self.SEARCH_ENDPOINT,
                    params={
                        "part": "snippet",
                        "type": "channel",
                        "q": query_str,
                        "maxResults": capped,
                        "key": self._api_key,
                    },
                )
                if search_resp.status_code >= 400:
                    logger.warning(
                        "YouTube search.list HTTP %s: %s",
                        search_resp.status_code,
                        search_resp.text[:200],
                    )
                    return None
                search_items = search_resp.json().get("items") or []
                channel_ids = [
                    item.get("id", {}).get("channelId", "").strip()
                    for item in search_items
                ]
                channel_ids = [cid for cid in channel_ids if cid]
                if not channel_ids:
                    return []

                channels_resp = await client.get(
                    self.CHANNELS_ENDPOINT,
                    params={
                        "part": "snippet",
                        "id": ",".join(channel_ids),
                        "key": self._api_key,
                    },
                )
                if channels_resp.status_code >= 400:
                    logger.warning(
                        "YouTube channels.list HTTP %s: %s",
                        channels_resp.status_code,
                        channels_resp.text[:200],
                    )
                    return None
                channel_items = channels_resp.json().get("items") or []
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("YouTube Data API v3 request failed: %s", exc)
            return None

        candidates: list[RawCandidate] = []
        for item in channel_items[:max_results]:
            channel_id = (item.get("id") or "").strip()
            snippet = item.get("snippet") or {}
            title = (snippet.get("title") or "").strip()
            description = (snippet.get("description") or "").strip()
            custom_url = (snippet.get("customUrl") or "").strip()
            country = (snippet.get("country") or "").strip() or None

            if custom_url:
                normalized_handle = (
                    custom_url if custom_url.startswith("@") else f"@{custom_url}"
                )
                url = f"https://www.youtube.com/{normalized_handle}"
                handle = normalized_handle
            elif channel_id:
                url = f"https://www.youtube.com/channel/{channel_id}"
                handle = f"channel/{channel_id}"
            else:
                continue

            candidates.append(
                RawCandidate(
                    source_platform="YouTube",
                    profile_platform="YouTube",
                    url=url,
                    title=title or handle,
                    snippet=description,
                    display_name=title or None,
                    handle=handle,
                    location_hint=country,
                )
            )
        return candidates

    async def _discover_via_search_backend(
        self,
        parsed_query: ParsedQuery,
        search_backend: SearchBackend,
        max_results: int,
    ) -> list[RawCandidate]:
        """Fallback discovery using site-scoped YouTube channel web search."""
        interest_clause = self.build_interest_clause(parsed_query)
        location_terms = self.build_location_terms(parsed_query)
        tail = " ".join(part for part in (interest_clause, location_terms) if part)
        query = (
            "(site:youtube.com/@ OR site:youtube.com/c/ OR site:youtube.com/channel/) "
            f"{tail}"
        ).strip()

        try:
            results = await search_backend.search(query, num_results=max_results)
        except SearchBackendError as exc:
            logger.warning("YouTubeAdapter search fallback failed: %s", exc)
            return []

        candidates: list[RawCandidate] = []
        seen_urls: set[str] = set()
        for item in results:
            extracted = _extract_channel_url_and_handle(item.url.strip())
            if not extracted:
                continue
            canonical_url, handle = extracted
            if canonical_url in seen_urls:
                continue
            seen_urls.add(canonical_url)
            candidates.append(
                RawCandidate(
                    source_platform="YouTube",
                    profile_platform="YouTube",
                    url=canonical_url,
                    title=item.title,
                    snippet=item.snippet,
                    display_name=_extract_display_name(item.title),
                    handle=handle,
                )
            )
            if len(candidates) >= max_results:
                break
        return candidates
