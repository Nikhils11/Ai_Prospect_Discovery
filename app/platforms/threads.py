"""Threads prospect discovery adapter using authorized web search."""

from __future__ import annotations

import logging
import re
from urllib.parse import urlparse

from app.platforms.base import BasePlatformAdapter
from app.platforms.search_backend import SearchBackend, SearchBackendError
from app.schemas import ParsedQuery, PlatformName, RawCandidate

logger = logging.getLogger(__name__)

_THREADS_HOSTS = frozenset({"threads.net", "www.threads.net", "threads.com", "www.threads.com"})
_NON_PROFILE_SEGMENTS = frozenset(
    {"post", "search", "login", "privacy", "terms", "help", "tag", "tags", "explore"}
)
_HANDLE_RE = re.compile(r"^[A-Za-z0-9._]{1,30}$")


def _extract_threads_profile(url: str) -> tuple[str, str] | None:
    """Normalize threads.com -> threads.net and return (canonical_url, handle), or None."""
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower().split(":")[0]
    if host not in _THREADS_HOSTS:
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

    canonical_url = f"https://www.threads.net/@{handle}"
    return canonical_url, handle


def _extract_display_name(title: str, handle: str) -> str | None:
    """Extract a clean display name from a Threads search result title."""
    cleaned = title.strip()
    if not cleaned:
        return None

    for separator in (
        "(@",
        " on Threads",
        "• Threads",
        "· Threads",
        "| Threads",
        "- Threads",
    ):
        if separator in cleaned:
            cleaned = cleaned.split(separator, 1)[0].strip()

    cleaned = cleaned.strip(" -–—|•·")
    if not cleaned:
        return None
    if cleaned.lstrip("@").lower() == handle.lower():
        return None
    return cleaned


class ThreadsAdapter(BasePlatformAdapter):
    """Discover public Threads profiles via site-scoped web search."""

    platform_name: PlatformName = "Threads"

    async def discover(
        self,
        parsed_query: ParsedQuery,
        search_backend: SearchBackend,
        max_results: int = 5,
    ) -> list[RawCandidate]:
        """Search for public Threads profiles matching the parsed query."""
        if max_results <= 0:
            return []

        interest_clause = self.build_interest_clause(parsed_query)
        location_terms = self.build_location_terms(parsed_query)
        query_parts = ["(site:threads.net OR site:threads.com)", interest_clause]
        if location_terms:
            query_parts.append(location_terms)
        query_parts.append("-inurl:/post/")
        query = " ".join(query_parts)

        fetch_count = max(1, min(max_results * 2, 10))
        try:
            results = await search_backend.search(query, num_results=fetch_count)
        except SearchBackendError as exc:
            logger.warning("Threads search failed: %s", exc)
            return []

        candidates: list[RawCandidate] = []
        seen_urls: set[str] = set()
        for result in results:
            extracted = _extract_threads_profile(result.url)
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
