"""X (Twitter) prospect discovery adapter with optional X API v2 fallback."""

from __future__ import annotations

import logging
import re
from urllib.parse import urlparse

import httpx

from app.platforms.base import BasePlatformAdapter
from app.platforms.search_backend import SearchBackend, SearchBackendError
from app.schemas import ParsedQuery, PlatformName, RawCandidate

logger = logging.getLogger(__name__)

_RESERVED_SEGMENTS = {
    "",
    "explore",
    "hashtag",
    "home",
    "i",
    "intent",
    "login",
    "notifications",
    "search",
    "settings",
    "share",
    "signup",
}
_DISALLOWED_SUBPATHS = ("/status/", "/search", "/hashtag/", "/statuses/")
_HANDLE_RE = re.compile(r"^[A-Za-z0-9_]{1,15}$")
_TITLE_HANDLE_RE = re.compile(r"\s*\(@[A-Za-z0-9_]+\).*$")


def _normalize_x_url_and_handle(url: str) -> tuple[str, str] | None:
    """Normalize twitter.com/x.com profile URLs to https://x.com/<handle>."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return None
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if host.startswith("mobile."):
        host = host[7:]
    if host not in ("x.com", "twitter.com"):
        return None

    path_lower = parsed.path.lower()
    if any(subpath in path_lower for subpath in _DISALLOWED_SUBPATHS):
        return None

    segments = [seg for seg in parsed.path.split("/") if seg]
    if not segments:
        return None
    handle = segments[0].lstrip("@")
    if handle.lower() in _RESERVED_SEGMENTS or not _HANDLE_RE.match(handle):
        return None

    return f"https://x.com/{handle}", handle


def _extract_display_name(title: str) -> str | None:
    """Extract display name from X/Twitter search result titles."""
    cleaned = title.strip()
    if not cleaned:
        return None
    cleaned = _TITLE_HANDLE_RE.sub("", cleaned).strip()
    for sep in (" / X", " / Twitter", " on X:", " on Twitter:", " - ", " | "):
        if sep in cleaned:
            cleaned = cleaned.split(sep, 1)[0].strip()
    return cleaned or None


class XAdapter(BasePlatformAdapter):
    """Discovers public X/Twitter profiles via web search and optional X API v2."""

    platform_name: PlatformName = "X"
    API_USERS_SEARCH_ENDPOINT = "https://api.x.com/2/users/search"

    def __init__(self, x_bearer_token: str = "", timeout_seconds: float = 10.0) -> None:
        self._bearer_token = x_bearer_token.strip()
        self._timeout = timeout_seconds

    async def discover(
        self,
        parsed_query: ParsedQuery,
        search_backend: SearchBackend,
        max_results: int = 5,
    ) -> list[RawCandidate]:
        """Search X/Twitter profiles, optionally supplementing via X API v2."""
        interest_clause = self.build_interest_clause(parsed_query)
        location_terms = self.build_location_terms(parsed_query)
        middle = " ".join(part for part in (interest_clause, location_terms) if part)
        query = (
            f"(site:x.com OR site:twitter.com) {middle} "
            "-inurl:/status/ -inurl:/search -inurl:/hashtag/"
        )

        candidates: list[RawCandidate] = []
        seen_handles: set[str] = set()

        try:
            results = await search_backend.search(query, num_results=max_results)
        except SearchBackendError as exc:
            logger.warning("XAdapter web search failed: %s", exc)
            results = []

        for item in results:
            normalized = _normalize_x_url_and_handle(item.url.strip())
            if not normalized:
                continue
            canonical_url, handle = normalized
            handle_key = handle.lower()
            if handle_key in seen_handles:
                continue
            seen_handles.add(handle_key)
            candidates.append(
                RawCandidate(
                    source_platform="X",
                    profile_platform="X",
                    url=canonical_url,
                    title=item.title,
                    snippet=item.snippet,
                    display_name=_extract_display_name(item.title),
                    handle=handle,
                )
            )
            if len(candidates) >= max_results:
                return candidates

        if self._bearer_token and len(candidates) < max_results:
            api_candidates = await self._search_x_api(
                parsed_query, max_results - len(candidates)
            )
            for candidate in api_candidates:
                handle_key = (candidate.handle or "").lower()
                if handle_key and handle_key in seen_handles:
                    continue
                if handle_key:
                    seen_handles.add(handle_key)
                candidates.append(candidate)
                if len(candidates) >= max_results:
                    break

        return candidates

    async def _search_x_api(
        self,
        parsed_query: ParsedQuery,
        limit: int,
    ) -> list[RawCandidate]:
        """Best-effort X API v2 user search; silently degrades on auth/tier errors."""
        location = (
            parsed_query.location.city
            or parsed_query.location.state
            or parsed_query.location.country
            or ""
        )
        query_text = " ".join(
            part for part in (parsed_query.interest.strip(), location.strip()) if part
        )
        if not query_text:
            return []

        headers = {"Authorization": f"Bearer {self._bearer_token}"}
        params = {
            "query": query_text,
            "max_results": max(1, min(limit, 10)),
            "user.fields": "name,username,description,location",
        }

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.get(
                    self.API_USERS_SEARCH_ENDPOINT, headers=headers, params=params
                )
            if response.status_code >= 400:
                logger.warning(
                    "X API v2 user search returned HTTP %s; skipping API supplement.",
                    response.status_code,
                )
                return []
            payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("X API v2 user search failed gracefully: %s", exc)
            return []

        candidates: list[RawCandidate] = []
        for user in payload.get("data") or []:
            username = (user.get("username") or "").strip().lstrip("@")
            if not username:
                continue
            name = (user.get("name") or username).strip()
            description = (user.get("description") or "").strip()
            user_location = (user.get("location") or "").strip() or None
            candidates.append(
                RawCandidate(
                    source_platform="X",
                    profile_platform="X",
                    url=f"https://x.com/{username}",
                    title=f"{name} (@{username}) / X",
                    snippet=description,
                    display_name=name,
                    handle=username,
                    location_hint=user_location,
                )
            )
        return candidates
