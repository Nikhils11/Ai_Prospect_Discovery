"""Facebook prospect discovery adapter using authorized web search."""

from __future__ import annotations

import logging
from urllib.parse import parse_qs, urlparse

from app.platforms.base import BasePlatformAdapter
from app.platforms.search_backend import SearchBackend, SearchBackendError
from app.schemas import ParsedQuery, PlatformName, RawCandidate

logger = logging.getLogger(__name__)

_FACEBOOK_HOSTS = frozenset(
    {
        "facebook.com",
        "www.facebook.com",
        "m.facebook.com",
        "mbasic.facebook.com",
        "web.facebook.com",
    }
)
_NON_PROFILE_SEGMENTS = frozenset(
    {
        "posts",
        "groups",
        "events",
        "watch",
        "videos",
        "permalink",
        "marketplace",
        "share",
        "reel",
        "reels",
        "stories",
        "photo",
        "photos",
        "login",
        "help",
        "policies",
        "privacy",
        "terms",
        "hashtag",
        "search",
    }
)
_NON_PROFILE_FILES = frozenset({"permalink.php", "story.php", "photo.php", "video.php", "login.php"})


def _extract_facebook_profile(url: str) -> tuple[str, str] | None:
    """Return (canonical_url, handle_or_slug) for a Facebook profile/page URL, or None."""
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower().split(":")[0]
    if host not in _FACEBOOK_HOSTS:
        return None

    segments = [seg for seg in parsed.path.split("/") if seg]
    if not segments:
        return None

    lowered_segments = [seg.lower() for seg in segments]
    if any(seg in _NON_PROFILE_SEGMENTS for seg in lowered_segments):
        return None
    if lowered_segments[0] in _NON_PROFILE_FILES:
        return None

    first = lowered_segments[0]
    if first == "profile.php":
        profile_ids = parse_qs(parsed.query).get("id") or []
        profile_id = profile_ids[0].strip() if profile_ids else ""
        if not profile_id:
            return None
        return f"https://www.facebook.com/profile.php?id={profile_id}", profile_id

    if first == "people" and len(segments) >= 3:
        name_slug = segments[1].strip()
        profile_id = segments[2].strip()
        if not name_slug or not profile_id:
            return None
        return f"https://www.facebook.com/people/{name_slug}/{profile_id}/", profile_id

    if first == "pages" and len(segments) >= 3:
        page_slug = segments[1].strip()
        page_id = segments[2].strip()
        if not page_slug or not page_id:
            return None
        return f"https://www.facebook.com/pages/{page_slug}/{page_id}", page_id

    slug = segments[0].lstrip("@").strip()
    if not slug:
        return None
    return f"https://www.facebook.com/{slug}", slug


def _extract_display_name(title: str) -> str | None:
    """Extract a clean display name from a Facebook search result title."""
    cleaned = title.strip()
    if not cleaned:
        return None

    for separator in (" | Facebook", " - Facebook", " • Facebook", " · Facebook"):
        if separator in cleaned:
            cleaned = cleaned.split(separator, 1)[0].strip()

    if " - " in cleaned:
        left = cleaned.split(" - ", 1)[0].strip()
        if left:
            cleaned = left

    cleaned = cleaned.strip(" -–—|•·")
    if not cleaned or cleaned.lower() in {"facebook", "log in or sign up to view"}:
        return None
    return cleaned


class FacebookAdapter(BasePlatformAdapter):
    """Discover public Facebook profiles and pages via site-scoped web search."""

    platform_name: PlatformName = "Facebook"

    async def discover(
        self,
        parsed_query: ParsedQuery,
        search_backend: SearchBackend,
        max_results: int = 5,
    ) -> list[RawCandidate]:
        """Search for public Facebook profiles/pages matching the parsed query."""
        if max_results <= 0:
            return []

        interest_clause = self.build_interest_clause(parsed_query)
        location_terms = self.build_location_terms(parsed_query)
        exclusions = (
            "-inurl:/posts/ -inurl:/groups/ -inurl:/events/ "
            "-inurl:/watch/ -inurl:/videos/ -inurl:/share/"
        )
        query_parts = ["site:facebook.com", interest_clause]
        if location_terms:
            query_parts.append(location_terms)
        query_parts.append(exclusions)
        query = " ".join(query_parts)

        fetch_count = max(1, min(max_results * 2, 10))
        try:
            results = await search_backend.search(query, num_results=fetch_count)
        except SearchBackendError as exc:
            logger.warning("Facebook search failed: %s", exc)
            return []

        candidates: list[RawCandidate] = []
        seen_urls: set[str] = set()
        for result in results:
            extracted = _extract_facebook_profile(result.url)
            if extracted is None:
                continue
            canonical_url, slug = extracted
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
                    display_name=_extract_display_name(result.title),
                    handle=slug,
                )
            )
            if len(candidates) >= max_results:
                break

        return candidates
