"""End-to-end prospect discovery orchestration service."""

from __future__ import annotations

import logging
from cachetools import TTLCache

from app.config import Settings
from app.platforms.base import BasePlatformAdapter
from app.platforms.facebook import FacebookAdapter
from app.platforms.google import GoogleAdapter
from app.platforms.instagram import InstagramAdapter
from app.platforms.linkedin import LinkedInAdapter
from app.platforms.search_backend import SearchBackend, create_search_backend
from app.platforms.threads import ThreadsAdapter
from app.platforms.whatsapp import WhatsAppAdapter
from app.platforms.x_platform import XAdapter
from app.platforms.youtube import YouTubeAdapter
from app.schemas import Prospect, ProspectResponse, TokenUsageStats
from app.services.deduplication_service import DeduplicationService
from app.services.llm_service import LLMService
from app.services.profile_extractor import ProfileExtractor
from app.services.query_service import QueryService
from app.services.relevance_service import RelevanceService
from app.services.search_service import SearchService

logger = logging.getLogger(__name__)

_COUNTRY_REGION_MAP: dict[str, str] = {
    "usa": "US",
    "us": "US",
    "united states": "US",
    "united states of america": "US",
    "uk": "GB",
    "united kingdom": "GB",
    "great britain": "GB",
    "england": "GB",
    "india": "IN",
    "uae": "AE",
    "united arab emirates": "AE",
    "canada": "CA",
    "australia": "AU",
    "germany": "DE",
    "france": "FR",
    "singapore": "SG",
}


class InvalidQueryError(ValueError):
    """Raised when the incoming query fails natural-language intent validation."""


def _resolve_country_region(country: str | None) -> str | None:
    """Map extracted country string to an ISO-3166 alpha-2 region code for phonenumbers."""
    if not country:
        return None
    normalized = " ".join(country.strip().lower().split())
    if normalized in _COUNTRY_REGION_MAP:
        return _COUNTRY_REGION_MAP[normalized]
    if len(normalized) == 2 and normalized.isalpha():
        return normalized.upper()
    return None


def _deduplicate_final_prospects(prospects: list[Prospect]) -> list[Prospect]:
    """Ensure final prospect list has no duplicate entries and clean social links."""
    cleaned: list[Prospect] = []
    seen_keys: set[tuple[str, str]] = set()
    for prospect in prospects:
        name = " ".join(prospect.name.strip().split())
        if not name or not prospect.social_link:
            continue

        unique_links = []
        seen_links: set[tuple[str, str]] = set()
        for link in prospect.social_link:
            link_key = (link.platform, link.link.strip())
            if link_key[1] and link_key not in seen_links:
                seen_links.add(link_key)
                unique_links.append(link.model_copy(update={"link": link_key[1]}))
        if not unique_links:
            continue

        dedup_key = (name.lower(), unique_links[0].link.lower())
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        cleaned.append(
            Prospect(
                name=name,
                location=prospect.location.strip() if prospect.location and prospect.location.strip() else None,
                social_link=unique_links,
            )
        )
    return cleaned


class ProspectDiscoveryService:
    """Coordinates query understanding, multi-platform search, extraction, dedup, and relevance."""

    def __init__(
        self,
        *,
        settings: Settings,
        llm_service: LLMService,
        query_service: QueryService,
        search_backend: SearchBackend,
        search_service: SearchService,
        profile_extractor: ProfileExtractor,
        deduplication_service: DeduplicationService,
        relevance_service: RelevanceService,
    ) -> None:
        self._settings = settings
        self._llm_service = llm_service
        self._query_service = query_service
        self._search_backend = search_backend
        self._search_service = search_service
        self._profile_extractor = profile_extractor
        self._deduplication_service = deduplication_service
        self._relevance_service = relevance_service
        self._response_cache: TTLCache[str, ProspectResponse] | None = (
            TTLCache(maxsize=256, ttl=settings.cache_ttl_seconds)
            if settings.cache_ttl_seconds > 0
            else None
        )

    @property
    def search_backend(self) -> SearchBackend:
        """Expose configured search backend for health checks."""
        return self._search_backend

    async def close(self) -> None:
        """Release underlying async client resources."""
        await self._llm_service.close()

    async def discover(self, raw_query: str) -> ProspectResponse:
        """Execute the full prospect discovery pipeline for a natural-language query."""
        cleaned_query = " ".join(raw_query.strip().split())
        cache_key = cleaned_query.lower()
        if self._response_cache is not None and cache_key in self._response_cache:
            logger.info("Returning cached prospect response for query=%r", cleaned_query)
            return self._response_cache[cache_key].model_copy(deep=True)

        stats = TokenUsageStats()

        # 1. Natural Language Query Understanding
        parsed_query = await self._query_service.parse_query(cleaned_query, stats=stats)
        if not parsed_query.is_valid_query:
            raise InvalidQueryError(
                parsed_query.rejection_reason
                or "Query does not express a valid prospect discovery intent."
            )

        # 2. Multi-Platform Concurrent Discovery
        if not self._search_backend.is_configured:
            logger.warning(
                "Primary search backend (%s) is not configured; only standalone platform APIs with keys will run.",
                self._settings.search_backend,
            )
        raw_candidates, platform_statuses = await self._search_service.discover_all(parsed_query)
        logger.info("Platform discovery statuses for %r: %s", cleaned_query, platform_statuses)

        # 3. Normalization, Contact Extraction & Safe Open-Web Enrichment
        default_region = _resolve_country_region(parsed_query.location.country)
        enriched_candidates = await self._profile_extractor.enrich_candidates(
            raw_candidates,
            default_region=default_region,
        )

        # 4. Cross-Platform Entity Resolution / Deduplication
        consolidated = self._deduplication_service.deduplicate(enriched_candidates)

        # 5. Deterministic Pre-Filter + Batched LLM Relevance Verification
        pre_filtered = self._relevance_service.pre_filter_candidates(consolidated)
        relevant_prospects = await self._relevance_service.evaluate_relevance(
            parsed_query,
            pre_filtered,
            stats=stats,
        )
        final_prospects = _deduplicate_final_prospects(relevant_prospects)

        logger.info(
            "Discovery completed for %r: raw=%d enriched=%d consolidated=%d filtered=%d final=%d tokens=(in:%d, out:%d, primary:%d, fallback:%d)",
            cleaned_query,
            len(raw_candidates),
            len(enriched_candidates),
            len(consolidated),
            len(pre_filtered),
            len(final_prospects),
            stats.input_tokens,
            stats.output_tokens,
            stats.primary_model_calls,
            stats.fallback_model_calls,
        )

        response = ProspectResponse(
            success=True,
            query=cleaned_query,
            total_prospects=len(final_prospects),
            prospects=final_prospects,
        )
        if self._response_cache is not None:
            self._response_cache[cache_key] = response.model_copy(deep=True)
        return response


def build_default_adapters(settings: Settings) -> list[BasePlatformAdapter]:
    """Instantiate all supported platform adapters in discovery priority order."""
    return [
        GoogleAdapter(),
        LinkedInAdapter(),
        XAdapter(
            x_bearer_token=settings.x_bearer_token,
            timeout_seconds=settings.request_timeout_seconds,
        ),
        YouTubeAdapter(
            youtube_api_key=settings.youtube_api_key,
            timeout_seconds=settings.request_timeout_seconds,
        ),
        InstagramAdapter(),
        FacebookAdapter(),
        ThreadsAdapter(),
        WhatsAppAdapter(),
    ]


def create_prospect_service(settings: Settings) -> ProspectDiscoveryService:
    """Factory that wires together all services and platform adapters."""
    llm_service = LLMService(settings)
    query_service = QueryService(
        llm_service=llm_service,
        cache_ttl_seconds=settings.cache_ttl_seconds,
    )
    search_backend = create_search_backend(settings)
    adapters = build_default_adapters(settings)
    search_service = SearchService(
        adapters=adapters,
        search_backend=search_backend,
        timeout_seconds=settings.request_timeout_seconds,
        max_results_per_platform=settings.max_results_per_platform,
    )
    profile_extractor = ProfileExtractor(settings)
    deduplication_service = DeduplicationService()
    relevance_service = RelevanceService(llm_service=llm_service)

    return ProspectDiscoveryService(
        settings=settings,
        llm_service=llm_service,
        query_service=query_service,
        search_backend=search_backend,
        search_service=search_service,
        profile_extractor=profile_extractor,
        deduplication_service=deduplication_service,
        relevance_service=relevance_service,
    )
