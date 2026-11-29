"""Pydantic schemas defining public API contracts and internal pipeline models."""

from typing import Literal
from pydantic import BaseModel, Field, field_validator

PlatformName = Literal[
    "Google",
    "LinkedIn",
    "X",
    "YouTube",
    "Instagram",
    "WhatsApp",
    "Facebook",
    "Email",
    "Threads",
    "Phone",
]


class ProspectRequest(BaseModel):
    """Incoming request body for POST /prospect-discovery."""

    query: str = Field(
        ...,
        min_length=3,
        max_length=300,
        description="Natural-language prospect discovery query.",
        examples=["Football lovers in Washington DC in USA"],
    )

    @field_validator("query")
    @classmethod
    def strip_and_validate_query(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if len(cleaned) < 3:
            raise ValueError("Query must contain at least 3 non-whitespace characters.")
        return cleaned


class SocialLink(BaseModel):
    """Verified public social profile or contact link."""

    platform: PlatformName
    link: str


class Prospect(BaseModel):
    """Consolidated prospect record returned in API response."""

    name: str
    location: str | None = None
    social_link: list[SocialLink] = Field(default_factory=list)


class ProspectResponse(BaseModel):
    """Top-level response payload for POST /prospect-discovery."""

    success: bool
    query: str
    total_prospects: int
    prospects: list[Prospect] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    """Structured error payload for graceful failure responses."""

    success: bool = False
    query: str | None = None
    error: str
    detail: str | None = None


# ---------------------------------------------------------------------------
# Internal Pipeline Models
# ---------------------------------------------------------------------------


class LocationSpec(BaseModel):
    """Structured geographic location extracted from the user query."""

    city: str | None = None
    state: str | None = None
    country: str | None = None


class ParsedQuery(BaseModel):
    """Structured intent extracted by the LLM query understanding step."""

    interest: str
    audience: str
    location: LocationSpec = Field(default_factory=LocationSpec)
    target_type: Literal["individual", "business", "both"] = "individual"
    search_keywords: list[str] = Field(default_factory=list)
    is_valid_query: bool = True
    rejection_reason: str | None = None


class RawCandidate(BaseModel):
    """Raw prospect candidate produced by a platform adapter before enrichment/dedup."""

    source_platform: PlatformName
    profile_platform: PlatformName
    url: str
    title: str
    snippet: str = ""
    display_name: str | None = None
    handle: str | None = None
    location_hint: str | None = None
    emails: list[str] = Field(default_factory=list)
    phones: list[str] = Field(default_factory=list)
    whatsapp_links: list[str] = Field(default_factory=list)
    outbound_links: list[SocialLink] = Field(default_factory=list)


class ConsolidatedProspect(BaseModel):
    """Deduplicated prospect cluster ready for batched relevance evaluation."""

    candidate_id: str
    name: str
    location: str | None = None
    social_links: list[SocialLink] = Field(default_factory=list)
    evidence_snippets: list[str] = Field(default_factory=list)
    handles: list[str] = Field(default_factory=list)


class RelevanceVerdict(BaseModel):
    """LLM judgment for one consolidated prospect candidate."""

    candidate_id: str
    is_relevant_prospect: bool
    canonical_name: str
    canonical_location: str | None = None
    interest_match: bool
    location_match: bool
    reason: str


class RelevanceBatchResponse(BaseModel):
    """Batched LLM output evaluating multiple consolidated candidates."""

    verdicts: list[RelevanceVerdict] = Field(default_factory=list)


class TokenUsageStats(BaseModel):
    """Tracks LLM token usage across pipeline steps for observability/costing."""

    primary_model_calls: int = 0
    fallback_model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
