"""LinkedIn prospect discovery adapter using site-scoped web search."""

from __future__ import annotations

import logging
import re
from urllib.parse import urlparse

from app.platforms.base import BasePlatformAdapter
from app.platforms.search_backend import SearchBackend, SearchBackendError, SearchResult
from app.schemas import ParsedQuery, PlatformName, RawCandidate

logger = logging.getLogger(__name__)

_EXCLUDED_PATH_SEGMENTS = ("/posts/", "/jobs/", "/pulse/", "/learning/", "/dir/")
_HANDLE_PATTERN = re.compile(r"^/(?:in|company)/([^/?#]+)", re.IGNORECASE)


def _is_valid_linkedin_profile_url(url: str) -> bool:
    """Allow only LinkedIn /in/ or /company/ URLs and filter noise paths."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    if host != "linkedin.com" and not host.endswith(".linkedin.com"):
        return False
    path_lower = parsed.path.lower()
    if any(segment in path_lower for segment in _EXCLUDED_PATH_SEGMENTS):
        return False
    return bool(_HANDLE_PATTERN.match(parsed.path))


def _extract_handle(url: str) -> str | None:
    """Extract the LinkedIn slug from /in/<handle> or /company/<handle>."""
    match = _HANDLE_PATTERN.match(urlparse(url).path)
    if not match:
        return None
    return match.group(1).strip("/") or None


def _extract_display_name(title: str) -> str | None:
    """Extract display name from a LinkedIn search result title."""
    cleaned = title.strip()
    if not cleaned:
        return None
    for sep in (" - ", " | ", " – "):
        if sep in cleaned:
            candidate = cleaned.split(sep, 1)[0].strip()
            if candidate:
                return candidate
    return cleaned


class LinkedInAdapter(BasePlatformAdapter):
    """Discovers public LinkedIn individual and company profiles."""

    platform_name: PlatformName = "LinkedIn"

    async def discover(
        self,
        parsed_query: ParsedQuery,
        search_backend: SearchBackend,
        max_results: int = 5,
    ) -> list[RawCandidate]:
        """Search public LinkedIn /in and optional /company profile pages."""
        interest_clause = self.build_interest_clause(parsed_query)
        location_terms = self.build_location_terms(parsed_query)
        tail = " ".join(part for part in (interest_clause, location_terms) if part)

        queries = [f"site:linkedin.com/in {tail}".strip()]
        if parsed_query.target_type in ("business", "both"):
            queries.append(f"site:linkedin.com/company {tail}".strip())

        per_query_limit = max_results if len(queries) == 1 else max(2, max_results)
        candidates: list[RawCandidate] = []
        seen_urls: set[str] = set()

        for query in queries:
            if len(candidates) >= max_results:
                break
            results = await self._safe_search(search_backend, query, per_query_limit)
            for item in results:
                url = item.url.strip()
                if not url or url in seen_urls or not _is_valid_linkedin_profile_url(url):
                    continue
                seen_urls.add(url)
                candidates.append(
                    RawCandidate(
                        source_platform="LinkedIn",
                        profile_platform="LinkedIn",
                        url=url,
                        title=item.title,
                        snippet=item.snippet,
                        display_name=_extract_display_name(item.title),
                        handle=_extract_handle(url),
                    )
                )
                if len(candidates) >= max_results:
                    break

        return candidates

    @staticmethod
    async def _safe_search(
        search_backend: SearchBackend,
        query: str,
        max_results: int,
    ) -> list[SearchResult]:
        try:
            return await search_backend.search(query, num_results=max_results)
        except SearchBackendError as exc:
            logger.warning("LinkedInAdapter search failed: %s", exc)
            return []
