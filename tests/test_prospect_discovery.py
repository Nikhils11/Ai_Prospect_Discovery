"""Comprehensive test suite covering NL query parsing, platforms, extraction, dedup, relevance, and API."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.platforms.facebook import FacebookAdapter
from app.platforms.google import GoogleAdapter
from app.platforms.instagram import InstagramAdapter
from app.platforms.linkedin import LinkedInAdapter
from app.platforms.search_backend import SearchBackendError, SearchResult
from app.platforms.threads import ThreadsAdapter
from app.platforms.whatsapp import WhatsAppAdapter
from app.platforms.x_platform import XAdapter
from app.platforms.youtube import YouTubeAdapter
from app.schemas import (
    ConsolidatedProspect,
    LocationSpec,
    ParsedQuery,
    Prospect,
    RawCandidate,
    RelevanceBatchResponse,
    RelevanceVerdict,
    SocialLink,
    TokenUsageStats,
)
from app.services.deduplication_service import DeduplicationService
from app.services.llm_service import LLMService, LLMServiceError
from app.services.profile_extractor import ProfileExtractor
from app.services.prospect_service import ProspectDiscoveryService
from app.services.query_service import QueryService
from app.services.relevance_service import RelevanceService
from app.services.search_service import SearchService
from app.utils.normalizers import (
    classify_url_platform,
    extract_handle_from_url,
    normalize_person_name,
    normalize_url,
)
from app.utils.validators import (
    is_valid_profile_url,
    validate_and_format_phone,
    validate_and_normalize_email,
    validate_whatsapp_link,
)


def _test_settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "llm_provider": "gemini",
        "gemini_api_key": "test-gemini-key",
        "gemini_primary_model": "gemini-2.5-flash-lite",
        "gemini_fallback_model": "gemini-2.5-flash",
        "openai_api_key": "test-openai-key",
        "openai_primary_model": "gpt-5-nano",
        "openai_fallback_model": "gpt-5-mini",
        "google_cse_api_key": "test-cse-key",
        "google_cse_cx": "test-cx-id",
        "cache_ttl_seconds": 1800,
    }
    defaults.update(overrides)
    return Settings(**defaults)


# ---------------------------------------------------------------------------
# 1. Validators & Normalizers
# ---------------------------------------------------------------------------


def test_url_normalization_and_classification() -> None:
    assert normalize_url("https://twitter.com/dcfootballfan/?utm_source=x&s=20") == "https://x.com/dcfootballfan"
    assert normalize_url("https://m.facebook.com/dc.soccer.club/?fbclid=123") == "https://facebook.com/dc.soccer.club"
    assert normalize_url("https://www.threads.com/@coach_dc/") == "https://threads.net/@coach_dc"

    assert classify_url_platform("https://www.linkedin.com/in/john-smith") == "LinkedIn"
    assert classify_url_platform("https://x.com/johnsmith") == "X"
    assert classify_url_platform("https://www.youtube.com/@johnsmith") == "YouTube"
    assert classify_url_platform("https://instagram.com/johnsmith") == "Instagram"
    assert classify_url_platform("https://facebook.com/johnsmith") == "Facebook"
    assert classify_url_platform("https://threads.net/@johnsmith") == "Threads"
    assert classify_url_platform("https://wa.me/12025550199") == "WhatsApp"
    assert classify_url_platform("https://johnsmithdc.com/about") == "Google"

    assert extract_handle_from_url("https://www.linkedin.com/in/john-smith-dc/", "LinkedIn") == "john-smith-dc"
    assert extract_handle_from_url("https://www.threads.net/@Coach_DC", "Threads") == "coach_dc"
    assert extract_handle_from_url("https://www.instagram.com/p/ABC123/", "Instagram") is None
    assert normalize_person_name("John Smith - Football Coach | LinkedIn") == "John Smith - Football Coach"


def test_validators_reject_noise_and_format_contacts() -> None:
    assert is_valid_profile_url("https://www.google.com/search?q=football") is False
    assert is_valid_profile_url("https://en.wikipedia.org/wiki/Football") is False
    assert is_valid_profile_url("https://www.linkedin.com/") is False
    assert is_valid_profile_url("https://x.com/fan/status/12345") is False
    assert is_valid_profile_url("https://www.instagram.com/reel/xyz/") is False
    assert is_valid_profile_url("https://www.linkedin.com/in/john-smith") is True
    assert is_valid_profile_url("https://dcfansite.org/about") is True

    assert validate_and_normalize_email("John.Smith@DCFootball.org") == "john.smith@dcfootball.org"
    assert validate_and_normalize_email("hero@2x.png") is None
    assert validate_and_normalize_email("user@example.com") is None
    assert validate_and_normalize_email("noreply@company.com") is None

    assert validate_and_format_phone("(202) 555-0148", default_region="US") == "tel:+12025550148"
    assert validate_and_format_phone("12345", default_region="US") is None

    assert validate_whatsapp_link("https://api.whatsapp.com/send?phone=+12025550148&text=Hi") == "https://wa.me/12025550148"
    assert validate_whatsapp_link("https://wa.me/971501234567") == "https://wa.me/971501234567"
    assert validate_whatsapp_link("https://wa.me/123") is None


# ---------------------------------------------------------------------------
# 2. LLM Primary -> Fallback & Query Understanding
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_llm_service_fallback_from_primary_to_fallback() -> None:
    settings = _test_settings()
    service = LLMService(settings)

    expected = ParsedQuery(
        interest="Football",
        audience="Football lovers",
        location=LocationSpec(city="Washington DC", state="District of Columbia", country="USA"),
        target_type="individual",
        search_keywords=["football", "soccer", "Washington DC football"],
    )

    call_models: list[str] = []

    async def fake_generate_content(**kwargs: object) -> SimpleNamespace:
        model = str(kwargs["model"])
        call_models.append(model)
        if model == "gemini-2.5-flash-lite":
            raise RuntimeError("Primary model returned invalid state")
        return SimpleNamespace(
            parsed=expected,
            usage_metadata=SimpleNamespace(prompt_token_count=120, candidates_token_count=60),
        )

    service._gemini_client = SimpleNamespace(
        aio=SimpleNamespace(
            models=SimpleNamespace(generate_content=AsyncMock(side_effect=fake_generate_content)),
            aclose=AsyncMock(),
        )
    )

    stats = TokenUsageStats()
    result = await service.parse_structured(
        system_prompt="sys",
        user_prompt="usr",
        response_model=ParsedQuery,
        stats=stats,
    )

    assert result.interest == "Football"
    assert call_models == ["gemini-2.5-flash-lite", "gemini-2.5-flash"]
    assert stats.primary_model_calls == 1
    assert stats.fallback_model_calls == 1
    assert stats.input_tokens == 120
    assert stats.output_tokens == 60


@pytest.mark.asyncio
async def test_llm_service_missing_key_raises() -> None:
    service = LLMService(_test_settings(gemini_api_key=""))
    with pytest.raises(LLMServiceError):
        await service.parse_structured(
            system_prompt="sys",
            user_prompt="usr",
            response_model=ParsedQuery,
        )


@pytest.mark.asyncio
async def test_query_service_caches_and_handles_five_practical_queries() -> None:
    test_cases = [
        (
            "Football lovers in Washington DC in USA",
            ParsedQuery(
                interest="Football",
                audience="Football lovers",
                location=LocationSpec(city="Washington DC", state="District of Columbia", country="USA"),
                target_type="individual",
                search_keywords=["football", "soccer", "DC United"],
            ),
        ),
        (
            "Digital marketing agency owners in New York USA",
            ParsedQuery(
                interest="Digital marketing",
                audience="Digital marketing agency owners",
                location=LocationSpec(city="New York", state="New York", country="USA"),
                target_type="business",
                search_keywords=["digital marketing agency", "SEO agency founder", "marketing CEO"],
            ),
        ),
        (
            "Startup founders in London UK",
            ParsedQuery(
                interest="Startups",
                audience="Startup founders",
                location=LocationSpec(city="London", state="England", country="UK"),
                target_type="individual",
                search_keywords=["startup founder", "CEO", "tech entrepreneur"],
            ),
        ),
        (
            "Cricket lovers in Ahmedabad India",
            ParsedQuery(
                interest="Cricket",
                audience="Cricket lovers",
                location=LocationSpec(city="Ahmedabad", state="Gujarat", country="India"),
                target_type="individual",
                search_keywords=["cricket", "cricket fan", "Gujarat Titans"],
            ),
        ),
        (
            "Restaurant owners in Dubai UAE",
            ParsedQuery(
                interest="Restaurants",
                audience="Restaurant owners",
                location=LocationSpec(city="Dubai", state="Dubai", country="UAE"),
                target_type="business",
                search_keywords=["restaurant owner", "restaurateur", "hospitality founder"],
            ),
        ),
    ]

    mock_llm = MagicMock(spec=LLMService)
    mock_llm.parse_structured = AsyncMock(side_effect=[expected for _, expected in test_cases])
    qs = QueryService(llm_service=mock_llm, cache_ttl_seconds=1800)

    for raw_query, expected in test_cases:
        parsed = await qs.parse_query(raw_query)
        assert parsed.interest == expected.interest
        assert parsed.location.city == expected.location.city

    # Repeated query with different casing/spacing should hit TTL cache
    cached = await qs.parse_query("  football lovers in washington dc in usa  ")
    assert cached.interest == "Football"
    assert mock_llm.parse_structured.call_count == 5


# ---------------------------------------------------------------------------
# 3. Platform Adapters & Concurrent Search Failure Isolation
# ---------------------------------------------------------------------------


class _FakeSearchBackend:
    def __init__(self, responses: dict[str, list[SearchResult]], fail_prefix: str | None = None) -> None:
        self._responses = responses
        self._fail_prefix = fail_prefix
        self.queries: list[str] = []

    @property
    def is_configured(self) -> bool:
        return True

    async def search(self, query: str, num_results: int = 5) -> list[SearchResult]:
        self.queries.append(query)
        if self._fail_prefix and self._fail_prefix in query:
            raise SearchBackendError("Simulated upstream failure")
        for key, items in self._responses.items():
            if key in query:
                return items[:num_results]
        return []


@pytest.mark.asyncio
async def test_platform_adapters_and_failure_isolation() -> None:
    parsed = ParsedQuery(
        interest="Football",
        audience="Football lovers",
        location=LocationSpec(city="Washington DC", state="District of Columbia", country="USA"),
        target_type="individual",
        search_keywords=["soccer", "DC United"],
    )

    backend = _FakeSearchBackend(
        responses={
            "-site:wikipedia.org": [
                SearchResult("Google Search", "https://www.google.com/search?q=football", "skip me", "google_cse"),
                SearchResult("Alex Morgan DC - About", "https://alexdcfootball.com/about", "DC football blogger", "google_cse"),
            ],
            "site:linkedin.com/in": [
                SearchResult("John Smith - Football Podcaster | LinkedIn", "https://www.linkedin.com/in/johnsmithdc", "Washington DC football host", "google_cse"),
                SearchResult("Job Posting", "https://www.linkedin.com/jobs/view/123", "skip job", "google_cse"),
            ],
            "site:x.com": [
                SearchResult("John Smith (@johnsmithdc) / X", "https://twitter.com/johnsmithdc", "DC football lover", "google_cse"),
                SearchResult("Post", "https://x.com/johnsmithdc/status/9999", "skip status", "google_cse"),
            ],
            "site:youtube.com": [
                SearchResult("DC Pitch TV - YouTube", "https://www.youtube.com/@dcpitchtv", "Football in Washington DC", "google_cse"),
            ],
            "site:instagram.com": [
                SearchResult("John Smith (@johnsmithdc) • Instagram photos and videos", "https://www.instagram.com/johnsmithdc/", "Football & DC", "google_cse"),
                SearchResult("Reel", "https://www.instagram.com/reel/abc/", "skip reel", "google_cse"),
            ],
            "site:facebook.com": [
                SearchResult("DC Football Fans | Facebook", "https://m.facebook.com/dcfootballfans", "Washington DC", "google_cse"),
            ],
            "site:threads.net": [
                SearchResult("Alex DC (@alexdc) on Threads", "https://www.threads.com/@alexdc", "Soccer in DC", "google_cse"),
            ],
            "site:wa.me": [
                SearchResult("DC Match Pickup", "https://wa.me/12025550199", "Chat with DC football organizer", "google_cse"),
            ],
        }
    )

    adapters = [
        GoogleAdapter(),
        LinkedInAdapter(),
        XAdapter(),
        YouTubeAdapter(),
        InstagramAdapter(),
        FacebookAdapter(),
        ThreadsAdapter(),
        WhatsAppAdapter(),
    ]

    # Inject one broken adapter to verify failure isolation
    class _BrokenAdapter(GoogleAdapter):
        platform_name = "Google"

        async def discover(self, parsed_query, search_backend, max_results=5):
            raise RuntimeError("Boom")

    service = SearchService(
        adapters=[_BrokenAdapter(), *adapters],
        search_backend=backend,
        timeout_seconds=5.0,
        max_results_per_platform=5,
    )
    candidates, statuses = await service.discover_all(parsed)

    assert "error: RuntimeError" in statuses["Google"] or statuses["Google"].startswith("ok")
    urls = {c.url for c in candidates}
    assert "https://www.google.com/search?q=football" not in urls
    assert "https://alexdcfootball.com/about" in urls
    assert "https://www.linkedin.com/in/johnsmithdc" in urls
    assert "https://x.com/johnsmithdc" in urls
    assert "https://www.youtube.com/@dcpitchtv" in urls
    assert "https://www.instagram.com/johnsmithdc/" in urls
    assert "https://www.facebook.com/dcfootballfans" in urls
    assert "https://www.threads.net/@alexdc" in urls
    assert "https://wa.me/12025550199" in urls


# ---------------------------------------------------------------------------
# 4. Profile Extractor (Open-Web HTML Enrichment & Walled Domain Skip)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_profile_extractor_parses_open_html_and_skips_walled_domains() -> None:
    settings = _test_settings()
    extractor = ProfileExtractor(settings)

    fetched_urls: list[str] = []

    html_body = """
    <html>
      <head><title>John Smith | DC Football</title></head>
      <body>
        <p>Washington DC football writer & organizer.</p>
        <a href="mailto:john@dcfootball.org">Email me</a>
        <a href="tel:+1 (202) 555-0148">Call</a>
        <a href="https://api.whatsapp.com/send?phone=12025550148">WhatsApp</a>
        <a href="https://www.linkedin.com/in/johnsmithdc?trk=public">LinkedIn</a>
        <a href="https://instagram.com/johnsmithdc/">Instagram</a>
      </body>
    </html>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        fetched_urls.append(str(request.url))
        return httpx.Response(200, text=html_body, headers={"content-type": "text/html"})

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    def mock_client_factory(*args: object, **kwargs: object) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    candidates = [
        RawCandidate(
            source_platform="Google",
            profile_platform="Google",
            url="https://dcfootball.org/about",
            title="John Smith",
            snippet="Football fan in Washington DC",
        ),
        RawCandidate(
            source_platform="LinkedIn",
            profile_platform="LinkedIn",
            url="https://www.linkedin.com/in/johnsmithdc",
            title="John Smith | LinkedIn",
            snippet="Contact: john@dcfootball.org",
        ),
    ]

    with patch("app.services.profile_extractor.httpx.AsyncClient", side_effect=mock_client_factory):
        enriched = await extractor.enrich_candidates(candidates, default_region="US")

    # Only open site was fetched; LinkedIn was NOT fetched
    assert fetched_urls == ["https://dcfootball.org/about"]

    google_cand = next(c for c in enriched if c.profile_platform == "Google")
    assert "john@dcfootball.org" in google_cand.emails
    assert "tel:+12025550148" in google_cand.phones
    assert "https://wa.me/12025550148" in google_cand.whatsapp_links
    outbound_urls = {(s.platform, s.link) for s in google_cand.outbound_links}
    assert ("LinkedIn", "https://linkedin.com/in/johnsmithdc") in outbound_urls or (
        "LinkedIn",
        "https://www.linkedin.com/in/johnsmithdc",
    ) in outbound_urls


# ---------------------------------------------------------------------------
# 5. Deduplication / Entity Resolution
# ---------------------------------------------------------------------------


def test_deduplication_merges_same_person_and_preserves_distinct_namesakes() -> None:
    dedup = DeduplicationService()

    candidates = [
        # Person 1: John Smith (merged via outbound LinkedIn link + shared email + handle)
        RawCandidate(
            source_platform="Google",
            profile_platform="Google",
            url="https://dcfootball.org/john",
            title="John Smith - DC Football Blog",
            snippet="Washington DC football supporter",
            display_name="John Smith",
            location_hint="Washington DC, USA",
            emails=["john@dcfootball.org"],
            whatsapp_links=["https://wa.me/12025550148"],
            outbound_links=[
                SocialLink(platform="LinkedIn", link="https://linkedin.com/in/johnsmithdc"),
                SocialLink(platform="Instagram", link="https://instagram.com/johnsmithdc"),
            ],
        ),
        RawCandidate(
            source_platform="LinkedIn",
            profile_platform="LinkedIn",
            url="https://linkedin.com/in/johnsmithdc",
            title="John Smith | LinkedIn",
            snippet="Football community organizer in Washington DC",
            display_name="John Smith",
            handle="johnsmithdc",
            location_hint="Washington DC, USA",
        ),
        RawCandidate(
            source_platform="X",
            profile_platform="X",
            url="https://x.com/johnsmithdc",
            title="John Smith (@johnsmithdc) / X",
            snippet="DC United and football lover",
            display_name="John Smith",
            handle="johnsmithdc",
            location_hint="Washington DC, USA",
        ),
        # Person 2: DIFFERENT John Smith (software/baseball, different handle & bio) -> MUST NOT MERGE
        RawCandidate(
            source_platform="LinkedIn",
            profile_platform="LinkedIn",
            url="https://linkedin.com/in/johnsmith-cloud-architect",
            title="John Smith - Cloud Architect | LinkedIn",
            snippet="Enterprise Kubernetes architect in Washington DC",
            display_name="John Smith",
            handle="johnsmith-cloud-architect",
            location_hint="Washington DC, USA",
        ),
    ]

    consolidated = dedup.deduplicate(candidates)
    assert len(consolidated) == 2

    cluster_1 = next(c for c in consolidated if any("dcfootball.org" in s.link for s in c.social_links))
    platforms_1 = {s.platform for s in cluster_1.social_links}
    assert {"Google", "LinkedIn", "Instagram", "X", "Email", "WhatsApp"}.issubset(platforms_1)

    cluster_2 = next(c for c in consolidated if any("johnsmith-cloud-architect" in s.link for s in c.social_links))
    assert len(cluster_2.social_links) == 1


# ---------------------------------------------------------------------------
# 6. Relevance Filtering & FastAPI Endpoint End-to-End
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_relevance_prefilter_and_batched_judge() -> None:
    mock_llm = MagicMock(spec=LLMService)
    mock_llm.parse_structured = AsyncMock(
        return_value=RelevanceBatchResponse(
            verdicts=[
                RelevanceVerdict(
                    candidate_id="cand_1",
                    is_relevant_prospect=True,
                    canonical_name="John Smith",
                    canonical_location="Washington DC, USA",
                    interest_match=True,
                    location_match=True,
                    reason="Active DC football organizer.",
                )
            ]
        )
    )

    rel = RelevanceService(llm_service=mock_llm)
    candidates = [
        ConsolidatedProspect(
            candidate_id="cand_noise",
            name="Top 10 Football Bars in Washington DC",
            social_links=[SocialLink(platform="Google", link="https://blog.example.org/top-10")],
            evidence_snippets=["Top 10 Football Bars in Washington DC"],
        ),
        ConsolidatedProspect(
            candidate_id="cand_1",
            name="John Smith | LinkedIn",
            location="Washington DC",
            social_links=[
                SocialLink(platform="LinkedIn", link="https://linkedin.com/in/johnsmithdc"),
                SocialLink(platform="Email", link="mailto:john@dcfootball.org"),
            ],
            evidence_snippets=["John Smith — DC football organizer in Washington DC"],
        ),
    ]

    filtered = rel.pre_filter_candidates(candidates)
    assert [c.candidate_id for c in filtered] == ["cand_1"]

    parsed = ParsedQuery(
        interest="Football",
        audience="Football lovers",
        location=LocationSpec(city="Washington DC", state="District of Columbia", country="USA"),
        target_type="individual",
    )
    prospects = await rel.evaluate_relevance(parsed, filtered)
    assert len(prospects) == 1
    assert prospects[0].name == "John Smith"
    assert prospects[0].location == "Washington DC, USA"
    assert prospects[0].social_link[1].link == "mailto:john@dcfootball.org"


def test_fastapi_endpoint_success_and_error_handling() -> None:
    settings = _test_settings()
    mock_llm = MagicMock(spec=LLMService)
    mock_llm.close = AsyncMock()
    mock_llm.parse_structured = AsyncMock(
        side_effect=[
            ParsedQuery(
                interest="Football",
                audience="Football lovers",
                location=LocationSpec(city="Washington DC", state="District of Columbia", country="USA"),
                target_type="individual",
                search_keywords=["soccer", "DC United"],
            ),
            RelevanceBatchResponse(
                verdicts=[
                    RelevanceVerdict(
                        candidate_id="cand_1",
                        is_relevant_prospect=True,
                        canonical_name="John Smith",
                        canonical_location="Washington DC, USA",
                        interest_match=True,
                        location_match=True,
                        reason="Verified DC football creator.",
                    )
                ]
            ),
        ]
    )

    fake_backend = _FakeSearchBackend(
        responses={
            "site:linkedin.com/in": [
                SearchResult(
                    "John Smith - Football Fan | LinkedIn",
                    "https://www.linkedin.com/in/johnsmithdc",
                    "Football fan in Washington DC. Email: john@dcfootball.org",
                    "google_cse",
                )
            ],
            "site:instagram.com": [
                SearchResult(
                    "John Smith (@johnsmithdc) • Instagram",
                    "https://www.instagram.com/johnsmithdc/",
                    "Washington DC football",
                    "google_cse",
                )
            ],
        }
    )

    service = ProspectDiscoveryService(
        settings=settings,
        llm_service=mock_llm,
        query_service=QueryService(mock_llm, cache_ttl_seconds=1800),
        search_backend=fake_backend,
        search_service=SearchService(
            adapters=[LinkedInAdapter(), InstagramAdapter()],
            search_backend=fake_backend,
        ),
        profile_extractor=ProfileExtractor(settings),
        deduplication_service=DeduplicationService(),
        relevance_service=RelevanceService(mock_llm),
    )

    app = create_app(settings=settings, prospect_service=service)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["llm_provider"] == "gemini"
        assert health.json()["primary_model"] == "gemini-2.5-flash-lite"
        assert health.json()["fallback_model"] == "gemini-2.5-flash"

        resp = client.post(
            "/prospect-discovery",
            json={"query": "Football lovers in Washington DC in USA"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["success"] is True
        assert body["query"] == "Football lovers in Washington DC in USA"
        assert body["total_prospects"] == 1
        assert body["prospects"][0]["name"] == "John Smith"
        assert body["prospects"][0]["location"] == "Washington DC, USA"
        platforms = {item["platform"] for item in body["prospects"][0]["social_link"]}
        assert platforms == {"LinkedIn", "Instagram", "Email"}

        # Validation error on empty query
        bad_resp = client.post("/prospect-discovery", json={"query": "  "})
        assert bad_resp.status_code == 422
        assert bad_resp.json()["success"] is False
