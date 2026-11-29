"""Validation and canonical formatting helpers for URLs, emails, phones, and WhatsApp links."""

import re
from urllib.parse import parse_qs, unquote, urlparse

import phonenumbers

from app.utils.normalizers import classify_url_platform

_SOCIAL_PLATFORMS = frozenset(
    {
        "LinkedIn",
        "X",
        "YouTube",
        "Instagram",
        "Facebook",
        "Threads",
        "WhatsApp",
    }
)

_BLOCKLISTED_DOMAINS: frozenset[str] = frozenset(
    {
        "wikipedia.org",
        "wikidata.org",
        "reddit.com",
        "quora.com",
        "yelp.com",
        "tripadvisor.com",
        "indeed.com",
        "glassdoor.com",
        "yellowpages.com",
    }
)

_SOCIAL_NON_PROFILE_SEGMENTS: frozenset[str] = frozenset(
    {
        "status",
        "p",
        "reel",
        "reels",
        "explore",
        "hashtag",
        "jobs",
        "posts",
        "groups",
        "events",
        "watch",
        "search",
        "login",
        "signup",
        "share",
    }
)

_GLOBAL_NON_PROFILE_SEGMENTS: frozenset[str] = frozenset({"login", "signup", "search"})

_GOOGLE_DOMAIN_RE = re.compile(r"^(?:[a-z0-9-]+\.)*google\.[a-z.]{2,}$", re.IGNORECASE)

_EMAIL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9._%+-]*[a-z0-9])?@[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,24}$")

_DISALLOWED_EMAIL_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".svg", ".webp", ".gif")

_PLACEHOLDER_EMAIL_DOMAINS: frozenset[str] = frozenset(
    {
        "example.com",
        "sentry.io",
        "wixpress.com",
        "domain.com",
        "test.com",
    }
)

_DISALLOWED_EMAIL_PREFIXES: tuple[str, ...] = (
    "noreply",
    "no-reply",
    "donotreply",
    "mailer-daemon",
)


def _host_matches(host: str, domain: str) -> bool:
    return host == domain or host.endswith(f".{domain}")


def is_valid_profile_url(url: str) -> bool:
    """Return True if the URL is an HTTP(S) profile or website link suitable for prospect discovery."""
    if not url or not isinstance(url, str):
        return False

    cleaned = url.strip()
    if not cleaned:
        return False

    try:
        parsed = urlparse(cleaned)
    except ValueError:
        return False

    if parsed.scheme.lower() not in {"http", "https"}:
        return False

    host = (parsed.hostname or "").lower().rstrip(".")
    if not host or "." not in host:
        return False

    path = parsed.path.lower()
    segments = [seg for seg in path.split("/") if seg]

    # Reject search engine results pages
    if _GOOGLE_DOMAIN_RE.match(host) and path.startswith("/search"):
        return False
    if _host_matches(host, "bing.com") and path.startswith("/search"):
        return False
    if _host_matches(host, "duckduckgo.com"):
        return False

    # Reject blocklisted directory, aggregator, and reference domains
    if any(_host_matches(host, domain) for domain in _BLOCKLISTED_DOMAINS):
        return False
    if _host_matches(host, "crunchbase.com") and path.startswith("/search"):
        return False
    if _host_matches(host, "medium.com") and path.startswith("/tag"):
        return False

    if any(seg in _GLOBAL_NON_PROFILE_SEGMENTS for seg in segments):
        return False

    platform = classify_url_platform(cleaned)
    if platform in _SOCIAL_PLATFORMS:
        # Reject bare social homepages (empty path)
        if not segments:
            return False
        # Reject social non-profile paths
        if any(seg in _SOCIAL_NON_PROFILE_SEGMENTS for seg in segments):
            return False
        # Reject incomplete LinkedIn profile prefixes
        if platform == "LinkedIn" and segments[0] in {"in", "company"} and len(segments) < 2:
            return False

    return True


def validate_and_normalize_email(email: str) -> str | None:
    """Validate email syntax and filter out asset filenames, placeholder domains, and no-reply addresses."""
    if not email or not isinstance(email, str):
        return None

    cleaned = email.strip()
    if cleaned.lower().startswith("mailto:"):
        cleaned = cleaned[7:].split("?", 1)[0]
    cleaned = unquote(cleaned).strip().lower()

    if not cleaned or ".." in cleaned or len(cleaned) > 254:
        return None

    if cleaned.endswith(_DISALLOWED_EMAIL_EXTENSIONS):
        return None

    if not _EMAIL_RE.match(cleaned):
        return None

    local_part, domain = cleaned.rsplit("@", 1)
    if any(_host_matches(domain, placeholder) for placeholder in _PLACEHOLDER_EMAIL_DOMAINS):
        return None

    if local_part.startswith(_DISALLOWED_EMAIL_PREFIXES):
        return None

    return cleaned


def validate_and_format_phone(phone: str, default_region: str | None = None) -> str | None:
    """Parse and validate a phone number using phonenumbers, returning 'tel:+...' in E.164 format."""
    if not phone or not isinstance(phone, str):
        return None

    cleaned = phone.strip()
    if cleaned.lower().startswith("tel:"):
        cleaned = cleaned[4:]
    cleaned = unquote(cleaned).strip()
    if not cleaned:
        return None

    region = default_region.upper() if default_region else None
    try:
        parsed = phonenumbers.parse(cleaned, region)
    except phonenumbers.NumberParseException:
        return None

    if not phonenumbers.is_possible_number(parsed) or not phonenumbers.is_valid_number(parsed):
        return None

    e164 = phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164)
    return f"tel:{e164}"


def _clean_whatsapp_digits(raw_value: str) -> str | None:
    candidate = unquote(raw_value).strip().lstrip("+")
    cleaned = re.sub(r"[\s().-]+", "", candidate)
    if not cleaned.isdigit():
        return None
    if not (7 <= len(cleaned) <= 15):
        return None
    if set(cleaned) == {"0"}:
        return None
    return cleaned


def validate_whatsapp_link(url: str) -> str | None:
    """Validate wa.me or api.whatsapp.com/send links and return canonical 'https://wa.me/<digits>'."""
    if not url or not isinstance(url, str):
        return None

    cleaned = url.strip()
    if not cleaned:
        return None
    if cleaned.startswith("//"):
        cleaned = f"https:{cleaned}"
    elif not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", cleaned):
        cleaned = f"https://{cleaned}"

    try:
        parsed = urlparse(cleaned)
    except ValueError:
        return None

    if parsed.scheme.lower() not in {"http", "https"}:
        return None

    host = (parsed.hostname or "").lower().rstrip(".")
    segments = [seg for seg in parsed.path.split("/") if seg]

    digits: str | None = None
    if host == "wa.me":
        if len(segments) == 1:
            digits = _clean_whatsapp_digits(segments[0])
    elif host == "api.whatsapp.com":
        if segments and segments[0].lower() == "send":
            query_params = parse_qs(parsed.query)
            phone_values = query_params.get("phone")
            if phone_values:
                digits = _clean_whatsapp_digits(phone_values[0])

    if not digits:
        return None
    return f"https://wa.me/{digits}"
