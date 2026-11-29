"""Instagram prospect discovery adapter using authorized web search."""

from __future__ import annotations

import logging
import re
from urllib.parse import urlparse

from app.platforms.base import BasePlatformAdapter
from app.platforms.search_backend import SearchBackend, SearchBackendError
from app.schemas import ParsedQuery, PlatformName, RawCandidate

logger = logging.getLogger(__name__)

_INSTAGRAM_HOSTS = frozenset({"instagram.com", "www.instagram.com", "m.instagram.com"})
_NON_PROFILE_SEGMENTS = frozenset(
    {
        "p",
        "reel",
        "reels",
        "explore",
        "tags",
        "accounts",
        "stories",
        "tv",
        "direct",
        "about",
        "developer",
        "directory",
        "legal",
        "privacy",
        "terms",
        "help",
        "popular",
    }
)
_HANDLE_RE = re.compile(r"^[A-Za-z0-9._]{1,30}$")


def _extract_instagram_profile(url: str) -> tuple[str, str] | None:
    """Return (canonical_url, handle) for a public Instagram profile URL, or None."""
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower().split(":")[0]
    if host not in _INSTAGRAM_HOSTS:
        return None

    segments = [seg for seg in parsed.path.split("/") if seg]
    if not segments:
        return None

    lowered_segments = [seg.lower() for seg in segments]
    if any(seg in _NON_PROFILE_SEGMENTS for seg in lowered_segments):
        return None

    handle = segments[0].lstrip("@").strip()
    if not handle or not _HANDLE_RE.match(handle):
        return None

    canonical_url = f"https://www.instagram.com/{handle}/"
    return canonical_url, handle


def _extract_display_name(title: str, handle: str) -> str | None:
    """Extract a clean display name from an Instagram search result title."""
    cleaned = title.strip()
    if not cleaned:
        return None

    for separator in ("(@", "• Instagram", "· Instagram", "| Instagram", "- Instagram"):
        if separator in cleaned:
            cleaned = cleaned.split(separator, 1)[0].strip()

    cleaned = cleaned.strip(" -–—|•·")
    if not cleaned:
        return None
    if cleaned.lstrip("@").lower() == handle.lower():
        return None
    return cleaned


class InstagramAdapter(BasePlatformAdapter):
    """Discover public Instagram profiles via site-scoped web search."""

    platform_name: PlatformName = "Instagram"

    async def discover(
        self,
        parsed_query: ParsedQuery,
        search_backend: SearchBackend,
        max_results: int = 5,
    ) -> list[RawCandidate]:
        """Search for public Instagram profiles matching the parsed query."""
        if max_results <= 0:
            return []

        interest_clause = self.build_interest_clause(parsed_query)
        location_terms = self.build_location_terms(parsed_query)
        exclusions = "-inurl:/p/ -inurl:/reel/ -inurl:/reels/ -inurl:/explore/ -inurl:/tags/"
        query_parts = ["site:instagram.com", interest_clause]
        if location_terms:
            query_parts.append(location_terms)
        query_parts.append(exclusions)
        query = " ".join(query_parts)

        fetch_count = max(1, min(max_results * 2, 10))
        try:
            results = await search_backend.search(query, num_results=fetch_count)
        except SearchBackendError as exc:
            logger.warning("Instagram search failed: %s", exc)
            return []

        candidates: list[RawCandidate] = []
        seen_urls: set[str] = set()
        for result in results:
            extracted = _extract_instagram_profile(result.url)
            if extracted is None:
                continue
            canonical_url, handle = extracted
            if canonical_url in seen_urls:
                continue
            seen_urls.add(canonical_url)

            candidates.append(
                RawCandidate(
                    source_platform=self.platform_name,
                    profile_platform=self.platform_name,
                    url=canonical_url,
                    title=result.title,
                    snippet=result.snippet,
                    display_name=_extract_display_name(result.title, handle),
                    handle=handle,
                )
            )
            if len(candidates) >= max_results:
                break

        return candidates
