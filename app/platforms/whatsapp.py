"""WhatsApp prospect discovery adapter using authorized web search."""

from __future__ import annotations

import logging
import re
from urllib.parse import parse_qs, urlparse

from app.platforms.base import BasePlatformAdapter
from app.platforms.search_backend import SearchBackend, SearchBackendError
from app.schemas import ParsedQuery, PlatformName, RawCandidate

logger = logging.getLogger(__name__)

_WHATSAPP_HOSTS = frozenset({"wa.me", "www.wa.me", "api.whatsapp.com"})
_WA_ME_PATTERN = re.compile(
    r"(?:https?://)?(?:www\.)?wa\.me/(?:\+|%2B)?(\d{7,16})(?=[/?#&\s\"'<>),.]|$)",
    re.IGNORECASE,
)
_API_WHATSAPP_PATTERN = re.compile(
    r"(?:https?://)?api\.whatsapp\.com/send[^\s\"'<>]*?[?&]phone=(?:\+|%2B)?(\d{7,16})(?=[&#\s\"'<>),.]|$)",
    re.IGNORECASE,
)


def _extract_direct_whatsapp_digits(url: str) -> str | None:
    """Extract digits if url is a direct wa.me or api.whatsapp.com link, else None."""
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower().split(":")[0]
    if host not in _WHATSAPP_HOSTS:
        return None

    if host in {"wa.me", "www.wa.me"}:
        match = _WA_ME_PATTERN.search(url)
        return match.group(1) if match else None

    if parsed.path.lower().startswith("/send"):
        phone_values = parse_qs(parsed.query).get("phone") or []
        if phone_values:
            digits = re.sub(r"\D", "", phone_values[0])
            if 7 <= len(digits) <= 16:
                return digits

    match = _API_WHATSAPP_PATTERN.search(url)
    return match.group(1) if match else None


def _extract_whatsapp_links_from_text(text: str) -> list[str]:
    """Scan text for wa.me/<digits> or api.whatsapp.com/send?phone=<digits> links."""
    if not text:
        return []

    found: list[str] = []
    seen: set[str] = set()
    for pattern in (_WA_ME_PATTERN, _API_WHATSAPP_PATTERN):
        for match in pattern.finditer(text):
            canonical = f"https://wa.me/{match.group(1)}"
            if canonical not in seen:
                seen.add(canonical)
                found.append(canonical)
    return found


def _is_direct_whatsapp_host(url: str) -> bool:
    """Return True if the URL host is wa.me or api.whatsapp.com."""
    host = urlparse(url.strip()).netloc.lower().split(":")[0]
    return host in _WHATSAPP_HOSTS


def _extract_display_name(title: str, is_direct_wa: bool) -> str | None:
    """Extract a clean display name from a WhatsApp or web page result title."""
    cleaned = title.strip()
    if not cleaned:
        return None

    lowered = cleaned.lower()
    if is_direct_wa and (
        lowered == "whatsapp"
        or lowered.startswith("share on whatsapp")
        or lowered.startswith("chat on whatsapp")
    ):
        return None

    for separator in (" | WhatsApp", " - WhatsApp", " on WhatsApp", " | ", " — ", " - "):
        if separator in cleaned:
            left = cleaned.split(separator, 1)[0].strip()
            if left:
                cleaned = left
                break

    cleaned = cleaned.strip(" -–—|•·")
    if not cleaned or cleaned.lower() in {"whatsapp", "share on whatsapp"}:
        return None
    return cleaned


class WhatsAppAdapter(BasePlatformAdapter):
    """Discover public WhatsApp business/contact links via authorized web search."""

    platform_name: PlatformName = "WhatsApp"

    async def discover(
        self,
        parsed_query: ParsedQuery,
        search_backend: SearchBackend,
        max_results: int = 5,
    ) -> list[RawCandidate]:
        """Search for public WhatsApp links and pages mentioning wa.me/ links."""
        if max_results <= 0:
            return []

        interest_clause = self.build_interest_clause(parsed_query)
        location_terms = self.build_location_terms(parsed_query)
        query_parts = ['(site:wa.me OR site:api.whatsapp.com OR "wa.me/")', interest_clause]
        if location_terms:
            query_parts.append(location_terms)
        query = " ".join(query_parts)

        fetch_count = max(1, min(max_results * 2, 10))
        try:
            results = await search_backend.search(query, num_results=fetch_count)
        except SearchBackendError as exc:
            logger.warning("WhatsApp search failed: %s", exc)
            return []

        candidates: list[RawCandidate] = []
        seen_urls: set[str] = set()
        for result in results:
            if _is_direct_whatsapp_host(result.url):
                digits = _extract_direct_whatsapp_digits(result.url)
                if not digits:
                    continue
                canonical_url = f"https://wa.me/{digits}"
                if canonical_url in seen_urls:
                    continue
                seen_urls.add(canonical_url)

                candidates.append(
                    RawCandidate(
                        source_platform=self.platform_name,
                        profile_platform="WhatsApp",
                        url=canonical_url,
                        title=result.title,
                        snippet=result.snippet,
                        display_name=_extract_display_name(result.title, is_direct_wa=True),
                        handle=digits,
                        whatsapp_links=[canonical_url],
                    )
                )
            else:
                wa_links = _extract_whatsapp_links_from_text(result.snippet)
                if not wa_links:
                    continue
                page_url = result.url.strip()
                if not page_url or page_url in seen_urls:
                    continue
                seen_urls.add(page_url)

                candidates.append(
                    RawCandidate(
                        source_platform=self.platform_name,
                        profile_platform="Google",
                        url=page_url,
                        title=result.title,
                        snippet=result.snippet,
                        display_name=_extract_display_name(result.title, is_direct_wa=False),
                        whatsapp_links=wa_links,
                    )
                )

            if len(candidates) >= max_results:
                break

        return candidates
