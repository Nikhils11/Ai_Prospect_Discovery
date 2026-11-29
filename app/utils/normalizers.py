"""URL, handle, and display-name normalization utilities."""

import re
from urllib.parse import parse_qsl, unquote, urlencode, urlparse, urlunparse

from app.schemas import PlatformName

_TRACKING_QUERY_PARAMS: frozenset[str] = frozenset(
    {
        "fbclid",
        "gclid",
        "ref",
        "ref_src",
        "ref_url",
        "trk",
        "igshid",
        "si",
        "s",
        "t",
        "mc_cid",
        "mc_eid",
    }
)

_HOST_ALIASES: dict[str, str] = {
    "twitter.com": "x.com",
    "www.twitter.com": "x.com",
    "mobile.twitter.com": "x.com",
    "m.twitter.com": "x.com",
    "www.x.com": "x.com",
    "m.facebook.com": "facebook.com",
    "web.facebook.com": "facebook.com",
    "mbasic.facebook.com": "facebook.com",
    "touch.facebook.com": "facebook.com",
    "threads.com": "threads.net",
    "www.threads.com": "threads.net",
}

_RESERVED_NON_PROFILE_PATHS: frozenset[str] = frozenset(
    {
        "login",
        "signup",
        "search",
        "p",
        "reel",
        "reels",
        "posts",
        "watch",
        "groups",
        "events",
        "hashtag",
        "explore",
        "share",
        "jobs",
        "status",
        "intent",
        "i",
        "home",
        "settings",
        "notifications",
        "messages",
        "accounts",
        "stories",
        "direct",
        "tv",
        "shorts",
        "playlist",
        "results",
        "feed",
        "help",
        "privacy",
        "policies",
        "about",
        "legal",
        "terms",
        "ads",
        "business",
        "developers",
        "marketplace",
        "gaming",
        "photo",
        "photos",
        "video",
        "videos",
    }
)

_NON_PROFILE_SEGMENT_TRIGGERS: frozenset[str] = frozenset(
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

_SCHEME_PREFIX_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")

_NAME_ARTIFACT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\s*\(@[^)]+\)\s*[•·|\-–—]?\s*Instagram(?:\s+photos\s+and\s+videos)?\s*$", re.IGNORECASE),
    re.compile(r"\s*[•·|\-–—]\s*Instagram(?:\s+photos\s+and\s+videos)?\s*$", re.IGNORECASE),
    re.compile(r"\s*[|\-–—]\s*LinkedIn\s*$", re.IGNORECASE),
    re.compile(r"\s*[|\-–—]\s*YouTube\s*$", re.IGNORECASE),
    re.compile(r"\s*(?:\(@[^)]+\)\s*)?/\s*(?:X|Twitter)\s*$", re.IGNORECASE),
    re.compile(r"\s*[|\-–—]\s*Facebook\s*$", re.IGNORECASE),
    re.compile(r"\s*(?:\(@[^)]+\)\s*)?(?:[•·|\-–—]\s*Threads(?:\s*,\s*Say\s+more)?|on\s+Threads)\s*$", re.IGNORECASE),
)


def _ensure_url_scheme(url: str) -> str:
    cleaned = url.strip()
    if not cleaned:
        return ""
    if cleaned.startswith("//"):
        return f"https:{cleaned}"
    if _SCHEME_PREFIX_RE.match(cleaned) or cleaned.lower().startswith(("mailto:", "tel:", "javascript:", "data:")):
        return cleaned
    return f"https://{cleaned}"


def _host_matches(host: str, domain: str) -> bool:
    return host == domain or host.endswith(f".{domain}")


def normalize_url(url: str) -> str:
    """Clean whitespace, ensure scheme, normalize social hosts, strip tracking params and trailing slash."""
    cleaned = url.strip()
    if not cleaned:
        return ""

    lower_cleaned = cleaned.lower()
    if lower_cleaned.startswith(("mailto:", "tel:")):
        return cleaned

    with_scheme = _ensure_url_scheme(cleaned)
    parsed = urlparse(with_scheme)

    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower().rstrip(".")
    host = _HOST_ALIASES.get(host, host)

    port = parsed.port
    if port is not None and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        netloc = f"{host}:{port}"
    else:
        netloc = host

    if parsed.username:
        auth = parsed.username if not parsed.password else f"{parsed.username}:{parsed.password}"
        netloc = f"{auth}@{netloc}" if netloc else auth

    path = parsed.path
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
        if not path:
            path = "/"

    filtered_query = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if k.lower() not in _TRACKING_QUERY_PARAMS and not k.lower().startswith("utm_")
    ]
    query = urlencode(filtered_query, doseq=True)

    return urlunparse((scheme, netloc, path, "", query, ""))


def classify_url_platform(url: str) -> PlatformName:
    """Map a URL's domain to a known PlatformName, falling back to Google for general websites."""
    cleaned = url.strip()
    if not cleaned:
        return "Google"

    lower_cleaned = cleaned.lower()
    if lower_cleaned.startswith("mailto:"):
        return "Email"
    if lower_cleaned.startswith("tel:"):
        return "Phone"

    parsed = urlparse(_ensure_url_scheme(cleaned))
    host = (parsed.hostname or "").lower().rstrip(".")

    if _host_matches(host, "linkedin.com"):
        return "LinkedIn"
    if _host_matches(host, "x.com") or _host_matches(host, "twitter.com"):
        return "X"
    if _host_matches(host, "youtube.com") or _host_matches(host, "youtu.be"):
        return "YouTube"
    if _host_matches(host, "instagram.com"):
        return "Instagram"
    if _host_matches(host, "facebook.com") or _host_matches(host, "fb.com"):
        return "Facebook"
    if _host_matches(host, "threads.net") or _host_matches(host, "threads.com"):
        return "Threads"
    if _host_matches(host, "wa.me") or _host_matches(host, "api.whatsapp.com") or _host_matches(host, "whatsapp.com"):
        return "WhatsApp"
    return "Google"


def extract_handle_from_url(url: str, platform: PlatformName) -> str | None:
    """Extract a clean lowercase profile handle for supported social platforms."""
    if not url or not url.strip():
        return None

    parsed = urlparse(_ensure_url_scheme(url.strip()))
    segments = [unquote(seg).strip() for seg in parsed.path.split("/") if seg.strip()]
    if not segments:
        return None

    lowered_segments = [seg.lower() for seg in segments]
    if any(seg in _NON_PROFILE_SEGMENT_TRIGGERS for seg in lowered_segments):
        return None

    if platform == "LinkedIn":
        if len(segments) >= 2 and lowered_segments[0] in {"in", "company"}:
            handle = segments[1].lstrip("@").lower()
            if handle and handle not in _RESERVED_NON_PROFILE_PATHS:
                return handle
        return None

    if platform in {"X", "Instagram", "Threads"}:
        handle = segments[0].lstrip("@").lower()
        if not handle or handle in _RESERVED_NON_PROFILE_PATHS:
            return None
        return handle

    if platform == "Facebook":
        handle = segments[0].lstrip("@").lower()
        if not handle or handle == "profile.php" or handle in _RESERVED_NON_PROFILE_PATHS:
            return None
        return handle

    if platform == "YouTube":
        first = segments[0]
        if first.startswith("@") and len(first) > 1:
            handle = first[1:].lower()
            return None if handle in _RESERVED_NON_PROFILE_PATHS else handle
        if lowered_segments[0] in {"c", "user"} and len(segments) >= 2:
            handle = segments[1].lstrip("@").lower()
            if handle and handle not in _RESERVED_NON_PROFILE_PATHS:
                return handle
        return None

    return None


def normalize_person_name(name: str) -> str:
    """Strip trailing platform title artifacts and collapse whitespace."""
    cleaned = " ".join(name.split())
    if not cleaned:
        return ""

    previous = None
    while cleaned and cleaned != previous:
        previous = cleaned
        for pattern in _NAME_ARTIFACT_PATTERNS:
            cleaned = pattern.sub("", cleaned).strip()

    return " ".join(cleaned.split())
