"""Base interface for modular multi-platform prospect discovery adapters."""

from abc import ABC, abstractmethod
from app.platforms.search_backend import SearchBackend
from app.schemas import ParsedQuery, PlatformName, RawCandidate


class BasePlatformAdapter(ABC):
    """Abstract base class all platform discovery modules implement."""

    platform_name: PlatformName

    @abstractmethod
    async def discover(
        self,
        parsed_query: ParsedQuery,
        search_backend: SearchBackend,
        max_results: int = 5,
    ) -> list[RawCandidate]:
        """Discover public prospect candidates for the given parsed query."""
        raise NotImplementedError

    @staticmethod
    def build_location_terms(parsed_query: ParsedQuery) -> str:
        """Build a concise quoted/unquoted location clause for search queries."""
        parts: list[str] = []
        if parsed_query.location.city:
            parts.append(f'"{parsed_query.location.city}"')
        elif parsed_query.location.state:
            parts.append(f'"{parsed_query.location.state}"')
        if parsed_query.location.country:
            parts.append(f'"{parsed_query.location.country}"')
        return " ".join(parts)

    @staticmethod
    def build_interest_clause(parsed_query: ParsedQuery, max_keywords: int = 2) -> str:
        """Build an interest OR clause combining primary interest and top keywords."""
        terms = [parsed_query.interest.strip()]
        for kw in parsed_query.search_keywords:
            cleaned = kw.strip()
            if cleaned and cleaned.lower() not in {t.lower() for t in terms}:
                terms.append(cleaned)
            if len(terms) >= max_keywords + 1:
                break
        if len(terms) == 1:
            return f'"{terms[0]}"'
        quoted = " OR ".join(f'"{t}"' for t in terms)
        return f"({quoted})"
