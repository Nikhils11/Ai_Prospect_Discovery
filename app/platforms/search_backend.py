"""Authorized web search backend abstractions (Google CSE primary, Serper/Tavily optional)."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Protocol
import httpx
from cachetools import TTLCache

from app.config import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchResult:
    """Single normalized web search result."""

    title: str
    url: str
    snippet: str
    source_backend: str


class SearchBackendError(RuntimeError):
    """Raised when a search backend fails or hits quota/rate limits."""


class SearchBackend(Protocol):
    """Protocol implemented by authorized web search clients."""

    @property
    def is_configured(self) -> bool:
        """Whether required credentials for this backend are present."""
        ...

    async def search(self, query: str, num_results: int = 5) -> list[SearchResult]:
        """Execute a web search and return normalized SearchResult records."""
        ...


class GoogleCustomSearchBackend:
    """Google Custom Search JSON API client with rate-limit semaphore and TTL caching."""

    ENDPOINT = "https://www.googleapis.com/customsearch/v1"

    def __init__(
        self,
        api_key: str,
        cx: str,
        timeout_seconds: float = 15.0,
        max_concurrent: int = 6,
        cache_ttl_seconds: int = 1800,
    ) -> None:
        self._api_key = api_key.strip()
        self._cx = cx.strip()
        self._timeout = timeout_seconds
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._cache: TTLCache[tuple[str, int], list[SearchResult]] = TTLCache(
            maxsize=512,
            ttl=max(cache_ttl_seconds, 1),
        )
        self._cache_enabled = cache_ttl_seconds > 0

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key and self._cx)

    async def search(self, query: str, num_results: int = 5) -> list[SearchResult]:
        if not self.is_configured:
            logger.warning("Google Custom Search is not configured (missing API key or CX).")
            return []

        capped_num = max(1, min(num_results, 10))
        cache_key = (query.strip(), capped_num)
        if self._cache_enabled and cache_key in self._cache:
            return self._cache[cache_key]

        params = {
            "key": self._api_key,
            "cx": self._cx,
            "q": query,
            "num": capped_num,
        }

        async with self._semaphore:
            try:
                async with httpx.AsyncClient(timeout=self._timeout) as client:
                    response = await client.get(self.ENDPOINT, params=params)
            except httpx.HTTPError as exc:
                raise SearchBackendError(f"Google CSE network error: {exc}") from exc

        if response.status_code == 429:
            raise SearchBackendError("Google CSE rate limit exceeded (HTTP 429).")
        if response.status_code in (401, 403):
            raise SearchBackendError(
                f"Google CSE authorization/quota error (HTTP {response.status_code}): {response.text[:200]}"
            )
        if response.status_code >= 400:
            raise SearchBackendError(
                f"Google CSE HTTP {response.status_code}: {response.text[:200]}"
            )

        payload = response.json()
        items = payload.get("items") or []
        results: list[SearchResult] = []
        for item in items:
            link = (item.get("link") or "").strip()
            title = (item.get("title") or "").strip()
            snippet = (item.get("snippet") or "").strip()
            if link and title:
                results.append(
                    SearchResult(
                        title=title,
                        url=link,
                        snippet=snippet,
                        source_backend="google_cse",
                    )
                )

        if self._cache_enabled:
            self._cache[cache_key] = results
        return results


class SerperSearchBackend:
    """Optional Serper.dev Google SERP API client."""

    ENDPOINT = "https://google.serper.dev/search"

    def __init__(
        self,
        api_key: str,
        timeout_seconds: float = 15.0,
        max_concurrent: int = 6,
        cache_ttl_seconds: int = 1800,
    ) -> None:
        self._api_key = api_key.strip()
        self._timeout = timeout_seconds
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._cache: TTLCache[tuple[str, int], list[SearchResult]] = TTLCache(
            maxsize=512,
            ttl=max(cache_ttl_seconds, 1),
        )
        self._cache_enabled = cache_ttl_seconds > 0

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    async def search(self, query: str, num_results: int = 5) -> list[SearchResult]:
        if not self.is_configured:
            return []

        capped_num = max(1, min(num_results, 10))
        cache_key = (query.strip(), capped_num)
        if self._cache_enabled and cache_key in self._cache:
            return self._cache[cache_key]

        headers = {"X-API-KEY": self._api_key, "Content-Type": "application/json"}
        body = {"q": query, "num": capped_num}

        async with self._semaphore:
            try:
                async with httpx.AsyncClient(timeout=self._timeout) as client:
                    response = await client.post(self.ENDPOINT, headers=headers, json=body)
            except httpx.HTTPError as exc:
                raise SearchBackendError(f"Serper network error: {exc}") from exc

        if response.status_code >= 400:
            raise SearchBackendError(f"Serper HTTP {response.status_code}: {response.text[:200]}")

        payload = response.json()
        results = [
            SearchResult(
                title=(item.get("title") or "").strip(),
                url=(item.get("link") or "").strip(),
                snippet=(item.get("snippet") or "").strip(),
                source_backend="serper",
            )
            for item in (payload.get("organic") or [])
            if item.get("link") and item.get("title")
        ]

        if self._cache_enabled:
            self._cache[cache_key] = results
        return results


class TavilySearchBackend:
    """Optional Tavily Search API client."""

    ENDPOINT = "https://api.tavily.com/search"

    def __init__(
        self,
        api_key: str,
        timeout_seconds: float = 15.0,
        max_concurrent: int = 6,
        cache_ttl_seconds: int = 1800,
    ) -> None:
        self._api_key = api_key.strip()
        self._timeout = timeout_seconds
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._cache: TTLCache[tuple[str, int], list[SearchResult]] = TTLCache(
            maxsize=512,
            ttl=max(cache_ttl_seconds, 1),
        )
        self._cache_enabled = cache_ttl_seconds > 0

    @property
    def is_configured(self) -> bool:
        return bool(self._api_key)

    async def search(self, query: str, num_results: int = 5) -> list[SearchResult]:
        if not self.is_configured:
            return []

        capped_num = max(1, min(num_results, 10))
        cache_key = (query.strip(), capped_num)
        if self._cache_enabled and cache_key in self._cache:
            return self._cache[cache_key]

        body = {
            "api_key": self._api_key,
            "query": query,
            "max_results": capped_num,
            "search_depth": "basic",
        }

        async with self._semaphore:
            try:
                async with httpx.AsyncClient(timeout=self._timeout) as client:
                    response = await client.post(self.ENDPOINT, json=body)
            except httpx.HTTPError as exc:
                raise SearchBackendError(f"Tavily network error: {exc}") from exc

        if response.status_code >= 400:
            raise SearchBackendError(f"Tavily HTTP {response.status_code}: {response.text[:200]}")

        payload = response.json()
        results = [
            SearchResult(
                title=(item.get("title") or "").strip(),
                url=(item.get("url") or "").strip(),
                snippet=(item.get("content") or "").strip(),
                source_backend="tavily",
            )
            for item in (payload.get("results") or [])
            if item.get("url") and item.get("title")
        ]

        if self._cache_enabled:
            self._cache[cache_key] = results
        return results


def create_search_backend(settings: Settings) -> SearchBackend:
    """Instantiate the configured search backend, defaulting to Google Custom Search."""
    preferred = settings.search_backend.strip().lower()
    if preferred == "serper" and settings.serper_api_key:
        return SerperSearchBackend(
            api_key=settings.serper_api_key,
            timeout_seconds=settings.request_timeout_seconds,
            max_concurrent=settings.max_concurrent_searches,
            cache_ttl_seconds=settings.cache_ttl_seconds,
        )
    if preferred == "tavily" and settings.tavily_api_key:
        return TavilySearchBackend(
            api_key=settings.tavily_api_key,
            timeout_seconds=settings.request_timeout_seconds,
            max_concurrent=settings.max_concurrent_searches,
            cache_ttl_seconds=settings.cache_ttl_seconds,
        )
    return GoogleCustomSearchBackend(
        api_key=settings.google_cse_api_key,
        cx=settings.google_cse_cx,
        timeout_seconds=settings.request_timeout_seconds,
        max_concurrent=settings.max_concurrent_searches,
        cache_ttl_seconds=settings.cache_ttl_seconds,
    )
