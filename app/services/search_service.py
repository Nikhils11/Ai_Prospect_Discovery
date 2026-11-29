"""Concurrent multi-platform search orchestration with failure isolation."""

from __future__ import annotations

import asyncio
import logging

from app.platforms.base import BasePlatformAdapter
from app.platforms.search_backend import SearchBackend
from app.schemas import ParsedQuery, RawCandidate

logger = logging.getLogger(__name__)


class SearchService:
    """Runs platform discovery adapters concurrently with per-adapter timeouts and URL dedup."""

    def __init__(
        self,
        adapters: list[BasePlatformAdapter],
        search_backend: SearchBackend,
        timeout_seconds: float = 15.0,
        max_results_per_platform: int = 5,
    ) -> None:
        self._adapters = list(adapters)
        self._search_backend = search_backend
        self._timeout = timeout_seconds
        self._max_results = max_results_per_platform

    async def _run_adapter(
        self,
        adapter: BasePlatformAdapter,
        parsed_query: ParsedQuery,
    ) -> list[RawCandidate]:
        return await asyncio.wait_for(
            adapter.discover(parsed_query, self._search_backend, self._max_results),
            timeout=self._timeout,
        )

    async def discover_all(
        self,
        parsed_query: ParsedQuery,
    ) -> tuple[list[RawCandidate], dict[str, str]]:
        """Execute all adapters concurrently, isolate failures, and deduplicate exact URLs."""
        if not self._adapters:
            return [], {}

        tasks = [self._run_adapter(adapter, parsed_query) for adapter in self._adapters]
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)

        candidates: list[RawCandidate] = []
        seen_urls: set[str] = set()
        statuses: dict[str, str] = {}

        for adapter, outcome in zip(self._adapters, outcomes):
            platform = adapter.platform_name

            if isinstance(outcome, asyncio.CancelledError):
                raise outcome

            if isinstance(outcome, asyncio.TimeoutError):
                logger.warning(
                    "Platform adapter '%s' timed out after %.1fs.",
                    platform,
                    self._timeout,
                )
                statuses[platform] = f"timeout ({self._timeout}s)"
                continue

            if isinstance(outcome, BaseException):
                logger.warning(
                    "Platform adapter '%s' failed: %s",
                    platform,
                    outcome,
                )
                statuses[platform] = f"error: {type(outcome).__name__}: {outcome}"
                continue

            added = 0
            for candidate in outcome:
                raw_url = candidate.url.strip()
                if not raw_url or raw_url in seen_urls:
                    continue
                seen_urls.add(raw_url)
                if raw_url != candidate.url:
                    candidate = candidate.model_copy(update={"url": raw_url})
                candidates.append(candidate)
                added += 1

            statuses[platform] = f"ok ({added} unique / {len(outcome)} raw)"

        return candidates, statuses
