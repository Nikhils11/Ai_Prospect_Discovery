"""Candidate normalization, snippet extraction, and safe open-web HTML enrichment."""

import asyncio
import logging
import re
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlparse

import httpx
import phonenumbers
from bs4 import BeautifulSoup, FeatureNotFound

from app.config import Settings
from app.schemas import PlatformName, RawCandidate, SocialLink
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

logger = logging.getLogger(__name__)

_MAX_HTML_BYTES = 250_000
_MAX_HTML_FETCH_URLS = 15

_EMAIL_TEXT_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,24}\b")
_WHATSAPP_TEXT_RE = re.compile(
    r"(?:https?://)?(?:wa\.me/[+\d()%-]+|api\.whatsapp\.com/send/?\?[^\s\"'<>]*phone=[+\d()%-]+[^\s\"'<>]*)",
    re.IGNORECASE,
)
_PHONE_FALLBACK_RE = re.compile(r"(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{2,4}[\s.-])\d{3,4}[\s.-]?\d{3,4}")

_SOCIAL_OUTBOUND_PLATFORMS: frozenset[PlatformName] = frozenset(
    {"LinkedIn", "X", "YouTube", "Instagram", "Facebook", "Threads", "WhatsApp"}
)

_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


@dataclass
class _ExtractedContactData:
    emails: list[str] = field(default_factory=list)
    phones: list[str] = field(default_factory=list)
    whatsapp_links: list[str] = field(default_factory=list)
    outbound_links: list[SocialLink] = field(default_factory=list)
    title: str | None = None
    description: str | None = None


def _is_walled_url(url: str, walled_domains: frozenset[str]) -> bool:
    host = (urlparse(url).hostname or "").lower().rstrip(".")
    if not host:
        return False
    return any(host == domain or host.endswith(f".{domain}") for domain in walled_domains)


def _merge_unique(existing: list[str], additions: list[str]) -> list[str]:
    seen = set(existing)
    merged = list(existing)
    for item in additions:
        if item not in seen:
            seen.add(item)
            merged.append(item)
    return merged


def _merge_social_links(existing: list[SocialLink], additions: list[SocialLink]) -> list[SocialLink]:
    seen = {(item.platform, item.link) for item in existing}
    merged = list(existing)
    for item in additions:
        key = (item.platform, item.link)
        if key not in seen:
            seen.add(key)
            merged.append(item)
    return merged


def _extract_contacts_from_text(text: str, default_region: str | None = None) -> tuple[list[str], list[str], list[str]]:
    if not text:
        return [], [], []

    emails: list[str] = []
    for match in _EMAIL_TEXT_RE.findall(text):
        normalized = validate_and_normalize_email(match)
        if normalized:
            emails.append(normalized)

    phones: list[str] = []
    matcher_region = default_region.upper() if default_region else "ZZ"
    try:
        for match in phonenumbers.PhoneNumberMatcher(text, matcher_region):
            formatted = validate_and_format_phone(match.raw_string, default_region=default_region)
            if formatted:
                phones.append(formatted)
    except Exception:
        pass

    for match in _PHONE_FALLBACK_RE.findall(text):
        formatted = validate_and_format_phone(match, default_region=default_region)
        if formatted:
            phones.append(formatted)

    whatsapp_links: list[str] = []
    for match in _WHATSAPP_TEXT_RE.findall(text):
        wa_link = validate_whatsapp_link(match)
        if wa_link:
            whatsapp_links.append(wa_link)

    return _merge_unique([], emails), _merge_unique([], phones), _merge_unique([], whatsapp_links)


class ProfileExtractor:
    """Enriches raw prospect candidates via text extraction and safe open-web HTML parsing."""

    WALLED_DOMAINS: frozenset[str] = frozenset(
        {
            "linkedin.com",
            "instagram.com",
            "facebook.com",
            "threads.net",
            "threads.com",
            "x.com",
            "twitter.com",
            "wa.me",
            "api.whatsapp.com",
        }
    )

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def enrich_candidates(
        self,
        candidates: list[RawCandidate],
        default_region: str | None = None,
    ) -> list[RawCandidate]:
        """Normalize candidates, extract contacts from snippets, and enrich open-web pages."""
        valid_candidates: list[RawCandidate] = []

        for candidate in candidates:
            normalized_url = normalize_url(candidate.url)
            if not is_valid_profile_url(normalized_url):
                continue

            platform = classify_url_platform(normalized_url)
            extracted_handle = extract_handle_from_url(normalized_url, platform)
            handle = extracted_handle or (candidate.handle.lstrip("@").lower() if candidate.handle else None)

            cleaned_name = normalize_person_name(candidate.display_name or candidate.title)
            display_name = cleaned_name or candidate.display_name

            text_blob = f"{candidate.title} {candidate.snippet}".strip()
            text_emails, text_phones, text_wa = _extract_contacts_from_text(text_blob, default_region=default_region)

            updated = candidate.model_copy(
                update={
                    "url": normalized_url,
                    "profile_platform": platform,
                    "handle": handle,
                    "display_name": display_name,
                    "emails": _merge_unique(candidate.emails, text_emails),
                    "phones": _merge_unique(candidate.phones, text_phones),
                    "whatsapp_links": _merge_unique(candidate.whatsapp_links, text_wa),
                }
            )
            valid_candidates.append(updated)

        if not valid_candidates:
            return []

        open_urls = self._select_open_urls(valid_candidates)
        if not open_urls:
            return valid_candidates

        fetched_data = await self._fetch_and_parse_many(open_urls, default_region=default_region)

        enriched: list[RawCandidate] = []
        for candidate in valid_candidates:
            data = fetched_data.get(candidate.url)
            if not data:
                enriched.append(candidate)
                continue

            title = candidate.title
            display_name = candidate.display_name
            if (not title.strip() or len(title.strip()) < 3 or title.strip() == candidate.url) and data.title:
                title = data.title
                if not display_name:
                    normalized_name = normalize_person_name(data.title)
                    if normalized_name:
                        display_name = normalized_name

            snippet = candidate.snippet
            if (not snippet.strip() or len(snippet.strip()) < 30) and data.description:
                snippet = f"{snippet.strip()} {data.description}".strip() if snippet.strip() else data.description

            filtered_outbound = [link for link in data.outbound_links if link.link != candidate.url]

            enriched.append(
                candidate.model_copy(
                    update={
                        "title": title,
                        "snippet": snippet,
                        "display_name": display_name,
                        "emails": _merge_unique(candidate.emails, data.emails),
                        "phones": _merge_unique(candidate.phones, data.phones),
                        "whatsapp_links": _merge_unique(candidate.whatsapp_links, data.whatsapp_links),
                        "outbound_links": _merge_social_links(candidate.outbound_links, filtered_outbound),
                    }
                )
            )

        return enriched

    def _select_open_urls(self, candidates: list[RawCandidate]) -> list[str]:
        google_urls: list[str] = []
        other_open_urls: list[str] = []
        seen: set[str] = set()

        for candidate in candidates:
            url = candidate.url
            if url in seen or _is_walled_url(url, self.WALLED_DOMAINS):
                continue
            seen.add(url)
            if candidate.profile_platform == "Google":
                google_urls.append(url)
            else:
                other_open_urls.append(url)

        return (google_urls + other_open_urls)[:_MAX_HTML_FETCH_URLS]

    async def _fetch_and_parse_many(
        self,
        urls: list[str],
        default_region: str | None = None,
    ) -> dict[str, _ExtractedContactData]:
        semaphore = asyncio.Semaphore(self.settings.max_concurrent_html_fetches)
        results: dict[str, _ExtractedContactData] = {}

        async with httpx.AsyncClient(
            timeout=self.settings.html_fetch_timeout_seconds,
            follow_redirects=True,
            max_redirects=3,
            headers=_DEFAULT_HEADERS,
        ) as client:
            tasks = [
                self._fetch_single(client, semaphore, url, default_region=default_region)
                for url in urls
            ]
            fetched = await asyncio.gather(*tasks, return_exceptions=True)

        for url, item in zip(urls, fetched):
            if isinstance(item, _ExtractedContactData):
                results[url] = item

        return results

    async def _fetch_single(
        self,
        client: httpx.AsyncClient,
        semaphore: asyncio.Semaphore,
        url: str,
        default_region: str | None = None,
    ) -> _ExtractedContactData | None:
        async with semaphore:
            try:
                async with client.stream("GET", url) as response:
                    if response.status_code >= 400:
                        return None

                    final_url = str(response.url)
                    if _is_walled_url(final_url, self.WALLED_DOMAINS):
                        return None

                    content_type = response.headers.get("content-type", "").lower()
                    if content_type and not any(
                        token in content_type for token in ("text/html", "application/xhtml+xml", "text/plain")
                    ):
                        return None

                    chunks: list[bytes] = []
                    total_bytes = 0
                    async for chunk in response.aiter_bytes():
                        remaining = _MAX_HTML_BYTES - total_bytes
                        if remaining <= 0:
                            break
                        if len(chunk) > remaining:
                            chunks.append(chunk[:remaining])
                            total_bytes += remaining
                            break
                        chunks.append(chunk)
                        total_bytes += len(chunk)

                    if not chunks:
                        return None

                    encoding = response.encoding or "utf-8"
                    html = b"".join(chunks).decode(encoding, errors="replace")
            except (httpx.HTTPError, asyncio.TimeoutError, ValueError) as exc:
                logger.debug("Skipping HTML fetch for %s: %s", url, exc)
                return None
            except Exception as exc:
                logger.debug("Unexpected error fetching %s: %s", url, exc)
                return None

        return self._parse_html(html, base_url=final_url, default_region=default_region)

    def _parse_html(
        self,
        html: str,
        base_url: str,
        default_region: str | None = None,
    ) -> _ExtractedContactData:
        try:
            soup = BeautifulSoup(html, "lxml")
        except FeatureNotFound:
            soup = BeautifulSoup(html, "html.parser")

        emails: list[str] = []
        phones: list[str] = []
        whatsapp_links: list[str] = []
        outbound_links: list[SocialLink] = []

        page_title: str | None = None
        if soup.title and soup.title.string:
            cleaned_title = " ".join(soup.title.string.split())
            if cleaned_title:
                page_title = cleaned_title[:300]

        meta_desc: str | None = None
        for attr_name in ("name", "property"):
            meta_tag = soup.find("meta", attrs={attr_name: re.compile(r"^(?:og:)?description$", re.IGNORECASE)})
            if meta_tag and meta_tag.get("content"):
                cleaned_desc = " ".join(str(meta_tag["content"]).split())
                if cleaned_desc:
                    meta_desc = cleaned_desc[:500]
                    break

        for anchor in soup.find_all("a", href=True):
            raw_href = str(anchor["href"]).strip()
            if not raw_href or raw_href.startswith(("#", "javascript:", "data:")):
                continue

            lower_href = raw_href.lower()
            if lower_href.startswith("mailto:"):
                email = validate_and_normalize_email(raw_href)
                if email:
                    emails.append(email)
                continue

            if lower_href.startswith("tel:"):
                phone = validate_and_format_phone(raw_href, default_region=default_region)
                if phone:
                    phones.append(phone)
                continue

            resolved_href = urljoin(base_url, raw_href)
            wa_link = validate_whatsapp_link(resolved_href)
            if wa_link:
                whatsapp_links.append(wa_link)
                outbound_links.append(SocialLink(platform="WhatsApp", link=wa_link))
                continue

            normalized_href = normalize_url(resolved_href)
            if not is_valid_profile_url(normalized_href):
                continue

            platform = classify_url_platform(normalized_href)
            if platform in _SOCIAL_OUTBOUND_PLATFORMS:
                outbound_links.append(SocialLink(platform=platform, link=normalized_href))

        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.decompose()

        visible_text = soup.get_text(separator=" ", strip=True)
        text_emails, text_phones, text_wa = _extract_contacts_from_text(visible_text, default_region=default_region)

        return _ExtractedContactData(
            emails=_merge_unique(emails, text_emails),
            phones=_merge_unique(phones, text_phones),
            whatsapp_links=_merge_unique(whatsapp_links, text_wa),
            outbound_links=_merge_social_links([], outbound_links),
            title=page_title,
            description=meta_desc,
        )
