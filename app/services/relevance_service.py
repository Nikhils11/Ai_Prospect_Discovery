"""Deterministic pre-filtering and batched LLM relevance verification for prospects."""

from __future__ import annotations

import json
import re
from urllib.parse import urlparse

from app.schemas import (
    ConsolidatedProspect,
    ParsedQuery,
    Prospect,
    RelevanceBatchResponse,
    SocialLink,
    TokenUsageStats,
)
from app.services.llm_service import LLMService

_MAX_CANDIDATES_PER_BATCH = 30

_NON_PROSPECT_TITLE_PATTERNS = (
    re.compile(r"^(?:top|best|worst|leading|biggest|famous|popular)\s+\d+\b", re.IGNORECASE),
    re.compile(r"^\d+\s+(?:best|top|great|popular|essential|amazing)\b", re.IGNORECASE),
    re.compile(
        r"^best\s+(?:of\b|places|ways|things|bars|clubs|teams|sites|blogs|podcasts|"
        r"accounts|profiles|people|players|coaches|leagues|articles|guides|tools|"
        r"apps|companies|agencies|services|restaurants|gyms|trainers)\b",
        re.IGNORECASE,
    ),
    re.compile(r"^best\s+.+\b(?:in|for|near|to)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:complete\s+guide|ultimate\s+guide|directory\s+of|list\s+of|how\s+to)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bwikipedia\b", re.IGNORECASE),
    re.compile(r"\b(?:jobs?\s+in|careers?\s+at|hiring\s+now|job\s+openings?)\b", re.IGNORECASE),
)

_NON_PROSPECT_SNIPPET_PATTERNS = (
    re.compile(r"from wikipedia,\s+the free encyclopedia", re.IGNORECASE),
    re.compile(r"\b(?:apply\s+(?:to|for)\s+.+\bjobs?|browse\s+.+\bjob\s+openings?)\b", re.IGNORECASE),
)

_NON_PROSPECT_DOMAINS = frozenset(
    {
        "wikipedia.org",
        "wikimedia.org",
        "wikidata.org",
        "britannica.com",
        "fandom.com",
        "wikia.com",
        "indeed.com",
        "glassdoor.com",
        "ziprecruiter.com",
        "monster.com",
        "simplyhired.com",
        "careerbuilder.com",
        "jooble.org",
        "snagajob.com",
        "cnn.com",
        "bbc.com",
        "bbc.co.uk",
        "nytimes.com",
        "washingtonpost.com",
        "reuters.com",
        "apnews.com",
        "theguardian.com",
        "foxnews.com",
        "nbcnews.com",
        "cbsnews.com",
        "abcnews.go.com",
        "usatoday.com",
        "espn.com",
        "bloomberg.com",
        "wsj.com",
        "forbes.com",
        "businessinsider.com",
    }
)

_NON_PROSPECT_PATH_PREFIXES: dict[str, tuple[str, ...]] = {
    "linkedin.com": ("/jobs", "/job", "/pulse", "/learning", "/salary"),
    "youtube.com": ("/results",),
    "x.com": ("/search", "/explore", "/i/"),
    "twitter.com": ("/search", "/explore", "/i/"),
    "instagram.com": ("/explore/",),
}

_RELEVANCE_SYSTEM_PROMPT = """You are a strict prospect verification and canonicalization judge.
Evaluate each candidate prospect ONLY against the provided query intent and the candidate's own evidence (name, location, platforms, and evidence_snippets).

Rules:
1. Base interest_match, location_match, and is_relevant_prospect ONLY on the provided evidence. Never invent names, URLs, handles, locations, or contact details.
2. Do NOT classify a candidate as a match on name alone without supporting interest or location evidence in location or evidence_snippets.
3. Reject generic articles, listicles ("Top 10", "Best ..."), encyclopedias, news stories, job postings/boards, and unrelated profiles (set is_relevant_prospect=false).
4. Set canonical_name to a clean person, community, or organization name by stripping platform suffixes/titles (e.g., "| LinkedIn", "- YouTube", "/ X", "• Instagram photos and videos").
5. Set canonical_location to a clean, normalized location string ONLY when a location is clearly evidenced in the candidate's location or evidence_snippets; otherwise set canonical_location to null.
6. Return one RelevanceVerdict for every candidate_id in the batch with a concise reason."""


def _is_valid_social_link(social_link: SocialLink) -> bool:
    """Return True if a SocialLink contains a syntactically plausible link/contact value."""
    value = social_link.link.strip()
    if not value:
        return False

    if social_link.platform == "Email":
        return "@" in value
    if social_link.platform == "Phone":
        return sum(ch.isdigit() for ch in value) >= 7
    if social_link.platform == "WhatsApp":
        lowered = value.lower()
        return (
            lowered.startswith(("http://", "https://", "whatsapp://"))
            or "wa.me/" in lowered
        )

    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _is_non_prospect_url(url: str) -> bool:
    """Return True if an HTTP(S) URL points to a known non-prospect domain or path."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False

    host = parsed.netloc.lower().split(":", 1)[0]
    if host.startswith("www."):
        host = host[4:]

    if any(host == domain or host.endswith(f".{domain}") for domain in _NON_PROSPECT_DOMAINS):
        return True

    path = parsed.path.lower()
    for domain, prefixes in _NON_PROSPECT_PATH_PREFIXES.items():
        if host == domain or host.endswith(f".{domain}"):
            if any(path.startswith(prefix) for prefix in prefixes):
                return True

    return False


def _matches_any_pattern(text: str, patterns: tuple[re.Pattern[str], ...]) -> bool:
    """Check whether text matches any compiled regular expression in patterns."""
    return any(pattern.search(text) for pattern in patterns)


class RelevanceService:
    """Pre-filters noisy candidates and verifies prospect relevance via batched LLM calls."""

    def __init__(self, llm_service: LLMService) -> None:
        """Initialize the relevance service with an LLMService."""
        self._llm_service = llm_service

    @staticmethod
    def pre_filter_candidates(
        candidates: list[ConsolidatedProspect],
    ) -> list[ConsolidatedProspect]:
        """Deterministically drop obvious non-prospects and entries with no valid links."""
        filtered: list[ConsolidatedProspect] = []
        for candidate in candidates:
            valid_links = [
                link for link in candidate.social_links if _is_valid_social_link(link)
            ]
            if not valid_links:
                continue

            name = " ".join(candidate.name.strip().split())
            if _matches_any_pattern(name, _NON_PROSPECT_TITLE_PATTERNS):
                continue

            if any(
                _matches_any_pattern(snippet, _NON_PROSPECT_SNIPPET_PATTERNS)
                for snippet in candidate.evidence_snippets
            ):
                continue

            http_links = [
                link.link
                for link in valid_links
                if link.link.strip().lower().startswith(("http://", "https://"))
            ]
            if http_links and all(_is_non_prospect_url(url) for url in http_links):
                continue

            filtered.append(candidate)

        return filtered

    async def evaluate_relevance(
        self,
        parsed_query: ParsedQuery,
        candidates: list[ConsolidatedProspect],
        stats: TokenUsageStats | None = None,
    ) -> list[Prospect]:
        """Evaluate up to 30 consolidated candidates in one batched LLM call."""
        if not candidates:
            return []

        batch = candidates[:_MAX_CANDIDATES_PER_BATCH]
        payload = {
            "query_intent": {
                "interest": parsed_query.interest,
                "audience": parsed_query.audience,
                "location": parsed_query.location.model_dump(exclude_none=True),
                "target_type": parsed_query.target_type,
                "search_keywords": parsed_query.search_keywords,
            },
            "candidates": [
                {
                    "candidate_id": candidate.candidate_id,
                    "name": candidate.name,
                    "location": candidate.location,
                    "platforms": list(
                        dict.fromkeys(link.platform for link in candidate.social_links)
                    ),
                    "evidence_snippets": candidate.evidence_snippets[:3],
                }
                for candidate in batch
            ],
        }

        batch_response = await self._llm_service.parse_structured(
            system_prompt=_RELEVANCE_SYSTEM_PROMPT,
            user_prompt=json.dumps(payload, ensure_ascii=False),
            response_model=RelevanceBatchResponse,
            reasoning_effort="low",
            stats=stats,
        )

        candidate_by_id = {c.candidate_id: c for c in batch}
        seen_ids: set[str] = set()
        confirmed: list[Prospect] = []

        for verdict in batch_response.verdicts:
            if verdict.candidate_id in seen_ids:
                continue
            candidate = candidate_by_id.get(verdict.candidate_id)
            if candidate is None:
                continue
            if not (
                verdict.is_relevant_prospect
                and (verdict.interest_match or verdict.location_match)
            ):
                continue

            seen_ids.add(verdict.candidate_id)
            canonical_name = verdict.canonical_name.strip() or candidate.name
            canonical_location = (
                verdict.canonical_location.strip()
                if verdict.canonical_location and verdict.canonical_location.strip()
                else None
            )
            confirmed.append(
                Prospect(
                    name=canonical_name,
                    location=canonical_location,
                    social_link=list(candidate.social_links),
                )
            )

        return confirmed
