"""Google web search adapter for discovering public personal and business web pages."""

from __future__ import annotations

import logging
import re
from urllib.parse import urlparse

from app.platforms.base import BasePlatformAdapter
from app.platforms.search_backend import SearchBackend, SearchBackendError, SearchResult
from app.schemas import ParsedQuery, PlatformName, RawCandidate

logger = logging.getLogger(__name__)

_EXCLUDED_SITES = (
    "-site:wikipedia.org "
    "-site:reddit.com "
    "-site:quora.com "
    "-site:linkedin.com "
    "-site:facebook.com "
    "-site:instagram.com "
    "-site:x.com "
    "-site:youtube.com"
)

_SOCIAL_HOST_MAP: dict[str, PlatformName] = {
    "linkedin.com": "LinkedIn",
    "x.com": "X",
    "twitter.com": "X",
    "youtube.com": "YouTube",
    "youtu.be": "YouTube",
    "instagram.com": "Instagram",
    "facebook.com": "Facebook",
    "fb.com": "Facebook",
    "threads.net": "Threads",
    "wa.me": "WhatsApp",
    "whatsapp.com": "WhatsApp",
}


def _infer_profile_platform(url: str) -> PlatformName:
    """Map known social domains to their PlatformName, defaulting to Google."""
    host = (urlparse(url).hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    for domain, platform in _SOCIAL_HOST_MAP.items():
        if host == domain or host.endswith(f".{domain}"):
            return platform
    return "Google"


def _is_blocked_google_url(url: str) -> bool:
    """Return True for google.com/search and non-HTTP URLs."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return True
    host = (parsed.hostname or "").lower()
    path = parsed.path.lower()
    if (host == "google.com" or host.endswith(".google.com")) and path.startswith("/search"):
        return True
    return False


def _extract_display_name(title: str) -> str | None:
    """Extract a clean candidate name from a web page title."""
    cleaned = title.strip()
    if not cleaned:
        return None
    parts = re.split(r"\s+[|\-–—:]\s+", cleaned, maxsplit=1)
    candidate = parts[0].strip()
    return candidate or cleaned


class GoogleAdapter(BasePlatformAdapter):
    """Discovers public individual and business web pages via web search."""

    platform_name: PlatformName = "Google"

    async def discover(
        self,
        parsed_query: ParsedQuery,
        search_backend: SearchBackend,
        max_results: int = 5,
    ) -> list[RawCandidate]:
        """Run 1-2 targeted web queries for public profile and contact pages."""
        interest_clause = self.build_interest_clause(parsed_query)
        location_terms = self.build_location_terms(parsed_query)
        base_terms = " ".join(part for part in (interest_clause, location_terms) if part)

        queries = [
            f'{base_terms} ("contact" OR "about" OR "bio" OR "email") {_EXCLUDED_SITES}',
        ]
        if parsed_query.target_type in ("business", "both"):
            queries.append(
                f'{base_terms} ("team" OR "club" OR "organization" OR "directory") {_EXCLUDED_SITES}'
            )
        else:
            queries.append(
                f'{base_terms} ("profile" OR "portfolio" OR "founder" OR "coach") {_EXCLUDED_SITES}'
            )

        candidates: list[RawCandidate] = []
        seen_urls: set[str] = set()

        for query in queries:
            if len(candidates) >= max_results:
                break
            results = await self._safe_search(search_backend, query, max_results)
            for item in results:
                url = item.url.strip()
                if not url or url in seen_urls or _is_blocked_google_url(url):
                    continue
                seen_urls.add(url)
                candidates.append(
                    RawCandidate(
                        source_platform="Google",
                        profile_platform=_infer_profile_platform(url),
                        url=url,
                        title=item.title,
                        snippet=item.snippet,
                        display_name=_extract_display_name(item.title),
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
            logger.warning("GoogleAdapter search failed: %s", exc)
            return []
