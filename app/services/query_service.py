"""Natural-language query understanding and TTL-cached intent extraction."""

from __future__ import annotations

from cachetools import TTLCache

from app.schemas import ParsedQuery, TokenUsageStats
from app.services.llm_service import LLMService

_QUERY_SYSTEM_PROMPT = """You are an intent extraction engine for a public prospect discovery system.
Given a user's natural-language discovery query, extract structured search parameters as JSON matching the schema:
- interest: Core topic, hobby, profession, niche, or industry (concise phrase).
- audience: Description of the target people, communities, or organizations being sought.
- location: Object with city, state, and country (use null for any unspecified or ambiguous field). Infer unambiguous state/region or country when clearly implied (for example, "Washington DC" -> city="Washington", state="District of Columbia", country="USA" if US context is stated or unambiguous).
- target_type: One of "individual", "business", or "both" depending on whether the query seeks people, organizations/businesses, or either.
- search_keywords: 3 to 5 high-signal domain terms, synonyms, or related phrases useful for finding relevant public profiles. NEVER invent or include fake person names, handles, or URLs.
- is_valid_query: true if the input expresses a meaningful prospect/people/community/business discovery intent; false if it is gibberish, random characters, nonsensical, or not a valid discovery request.
- rejection_reason: Concise explanation when is_valid_query is false; otherwise null."""


class QueryService:
    """Parses raw discovery queries into structured ParsedQuery objects with TTL caching."""

    def __init__(
        self,
        llm_service: LLMService,
        cache_ttl_seconds: int = 1800,
    ) -> None:
        """Initialize the query service with an LLMService and optional TTL cache."""
        self._llm_service = llm_service
        self._cache: TTLCache[str, ParsedQuery] | None = (
            TTLCache(maxsize=512, ttl=cache_ttl_seconds)
            if cache_ttl_seconds > 0
            else None
        )

    async def parse_query(
        self,
        raw_query: str,
        stats: TokenUsageStats | None = None,
    ) -> ParsedQuery:
        """Parse and validate a natural-language prospect query, using TTL cache by lowercase text."""
        normalized = " ".join(raw_query.strip().split())
        if not normalized:
            return ParsedQuery(
                interest="",
                audience="",
                is_valid_query=False,
                rejection_reason="Query must not be empty.",
            )

        cache_key = normalized.lower()
        if self._cache is not None and cache_key in self._cache:
            return self._cache[cache_key].model_copy(deep=True)

        parsed = await self._llm_service.parse_structured(
            system_prompt=_QUERY_SYSTEM_PROMPT,
            user_prompt=f"Discovery query: {normalized}",
            response_model=ParsedQuery,
            reasoning_effort="minimal",
            stats=stats,
        )

        cleaned_keywords = [
            kw.strip() for kw in parsed.search_keywords if kw and kw.strip()
        ]
        if cleaned_keywords != parsed.search_keywords:
            parsed = parsed.model_copy(update={"search_keywords": cleaned_keywords})

        if self._cache is not None:
            self._cache[cache_key] = parsed.model_copy(deep=True)

        return parsed
