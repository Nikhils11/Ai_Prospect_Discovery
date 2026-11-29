"""Union-Find prospect deduplication and cluster consolidation service."""

from __future__ import annotations

from difflib import SequenceMatcher
import re
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from app.schemas import ConsolidatedProspect, PlatformName, RawCandidate, SocialLink

GENERIC_HANDLES: frozenset[str] = frozenset(
    {
        "home",
        "about",
        "contact",
        "info",
        "admin",
        "support",
        "official",
        "news",
        "blog",
        "team",
        "user",
        "profile",
    }
)

_PLATFORM_NAME_PRIORITY: dict[PlatformName, int] = {
    "LinkedIn": 0,
    "Google": 1,
    "YouTube": 2,
    "Facebook": 3,
    "Instagram": 4,
    "Threads": 5,
    "X": 6,
    "WhatsApp": 7,
    "Email": 8,
    "Phone": 9,
}

_TRACKING_QUERY_PARAMS: frozenset[str] = frozenset(
    {
        "fbclid",
        "gclid",
        "igshid",
        "si",
        "ref",
        "ref_src",
        "ref_url",
        "feature",
        "mc_cid",
        "mc_eid",
        "s",
        "t",
        "_ga",
    }
)

_MEANINGFUL_QUERY_PARAMS: frozenset[str] = frozenset({"id", "v", "channel", "user", "phone"})

_SEARCH_HOSTS: frozenset[str] = frozenset(
    {
        "google.com",
        "bing.com",
        "duckduckgo.com",
        "search.yahoo.com",
        "yahoo.com",
        "baidu.com",
        "yandex.com",
        "yandex.ru",
        "webcache.googleusercontent.com",
        "translate.google.com",
    }
)

_MAJOR_PLATFORM_HOSTS: frozenset[str] = frozenset(
    {
        "facebook.com",
        "instagram.com",
        "x.com",
        "twitter.com",
        "linkedin.com",
        "youtube.com",
        "youtu.be",
        "threads.net",
        "tiktok.com",
        "wa.me",
        "whatsapp.com",
        "api.whatsapp.com",
        "chat.whatsapp.com",
        "google.com",
        "apple.com",
        "play.google.com",
        "apps.apple.com",
        "linktr.ee",
        "bit.ly",
        "t.co",
        "tinyurl.com",
        "github.com",
        "medium.com",
        "substack.com",
        "wordpress.com",
        "wix.com",
        "squarespace.com",
        "gmail.com",
        "outlook.com",
        "yahoo.com",
    }
)

_GENERIC_PATHS: frozenset[str] = frozenset(
    {
        "",
        "/",
        "/home",
        "/about",
        "/contact",
        "/info",
        "/privacy",
        "/privacy-policy",
        "/terms",
        "/terms-of-service",
        "/cookies",
        "/cookie-policy",
        "/login",
        "/signup",
        "/register",
        "/help",
        "/support",
        "/share",
        "/sharer",
        "/sharer.php",
        "/intent/tweet",
        "/intent/user",
        "/feed",
        "/watch",
        "/explore",
        "/reels",
        "/shorts",
    }
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "about",
        "account",
        "after",
        "also",
        "been",
        "being",
        "channel",
        "connect",
        "contact",
        "email",
        "facebook",
        "followers",
        "following",
        "from",
        "google",
        "have",
        "here",
        "home",
        "http",
        "https",
        "instagram",
        "into",
        "join",
        "just",
        "like",
        "linkedin",
        "more",
        "official",
        "only",
        "over",
        "page",
        "phone",
        "photos",
        "posts",
        "profile",
        "site",
        "some",
        "subscribe",
        "than",
        "that",
        "their",
        "them",
        "then",
        "there",
        "they",
        "this",
        "threads",
        "twitter",
        "very",
        "videos",
        "view",
        "were",
        "whatsapp",
        "what",
        "when",
        "where",
        "which",
        "will",
        "with",
        "www",
        "your",
        "youtube",
    }
)

_LOCATION_ALIASES: dict[str, str] = {
    "united states": "usa",
    "united states of america": "usa",
    "u.s.a": "usa",
    "u.s": "usa",
    "us": "usa",
    "united kingdom": "uk",
    "great britain": "uk",
    "d.c": "dc",
}

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_PLACEHOLDER_EMAIL_DOMAINS: frozenset[str] = frozenset(
    {"example.com", "example.org", "example.net", "test.com", "domain.com"}
)
_PLACEHOLDER_EMAIL_PREFIXES: tuple[str, ...] = (
    "noreply@",
    "no-reply@",
    "donotreply@",
    "do-not-reply@",
)
_TITLE_SPLIT_RE = re.compile(r"\s+(?:\||-|–|—|•|:)\s+|\s+\(@")
_TITLE_PLATFORM_SUFFIX_RE = re.compile(
    r"\s*(?:\||-|–|—|•|/)\s*(?:LinkedIn|YouTube|Instagram|Facebook|Twitter|X|Threads|WhatsApp|Google).*$",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class _UnionFind:
    """Disjoint-Set structure with path compression and union by rank."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


class DeduplicationService:
    """Clusters RawCandidate records into ConsolidatedProspect entities via Union-Find."""

    def deduplicate(self, candidates: list[RawCandidate]) -> list[ConsolidatedProspect]:
        """Deduplicate and merge raw candidates into consolidated prospect clusters."""
        n = len(candidates)
        if n == 0:
            return []

        uf = _UnionFind(n)

        url_index: dict[str, int] = {}
        email_index: dict[str, int] = {}
        phone_index: dict[str, int] = {}
        wa_index: dict[str, int] = {}
        outbound_index: dict[str, int] = {}
        handle_buckets: dict[str, list[int]] = {}

        norm_candidate_urls: list[str] = [""] * n
        norm_outbound_urls: list[list[str]] = [[] for _ in range(n)]

        # Pass 1: Hard merge signals
        for idx, cand in enumerate(candidates):
            norm_url = self._normalize_url(cand.url)
            norm_candidate_urls[idx] = norm_url
            if norm_url:
                if norm_url in url_index:
                    uf.union(idx, url_index[norm_url])
                else:
                    url_index[norm_url] = idx

            for raw_email in cand.emails:
                norm_email = self._normalize_email(raw_email)
                if norm_email:
                    if norm_email in email_index:
                        uf.union(idx, email_index[norm_email])
                    else:
                        email_index[norm_email] = idx

            for raw_phone in cand.phones:
                norm_phone = self._normalize_phone(raw_phone)
                if norm_phone:
                    if norm_phone in phone_index:
                        uf.union(idx, phone_index[norm_phone])
                    else:
                        phone_index[norm_phone] = idx

            for raw_wa in cand.whatsapp_links:
                wa_key, wa_phone = self._normalize_whatsapp_key(raw_wa)
                if wa_key:
                    if wa_key in wa_index:
                        uf.union(idx, wa_index[wa_key])
                    else:
                        wa_index[wa_key] = idx
                if wa_phone:
                    if wa_phone in phone_index:
                        uf.union(idx, phone_index[wa_phone])
                    else:
                        phone_index[wa_phone] = idx

            for social in cand.outbound_links:
                link = social.link.strip()
                if not link:
                    continue
                lower_link = link.lower()
                if lower_link.startswith("mailto:"):
                    norm_email = self._normalize_email(link[7:])
                    if norm_email:
                        if norm_email in email_index:
                            uf.union(idx, email_index[norm_email])
                        else:
                            email_index[norm_email] = idx
                    continue
                if lower_link.startswith("tel:"):
                    norm_phone = self._normalize_phone(link[4:])
                    if norm_phone:
                        if norm_phone in phone_index:
                            uf.union(idx, phone_index[norm_phone])
                        else:
                            phone_index[norm_phone] = idx
                    continue

                if self._is_search_url(link):
                    continue

                norm_out = self._normalize_url(link)
                if not norm_out:
                    continue
                norm_outbound_urls[idx].append(norm_out)

                if not self._is_generic_url(link):
                    if norm_out in outbound_index:
                        uf.union(idx, outbound_index[norm_out])
                    else:
                        outbound_index[norm_out] = idx

            norm_handle = self._normalize_handle(cand.handle)
            if norm_handle:
                handle_buckets.setdefault(norm_handle, []).append(idx)

        # Outbound link of A equals primary URL of B
        for idx, out_urls in enumerate(norm_outbound_urls):
            for out_url in out_urls:
                if out_url in url_index:
                    uf.union(idx, url_index[out_url])

        # Handle matches with compatible name or location_hint
        for norm_handle, indices in handle_buckets.items():
            if len(indices) < 2:
                continue
            for i in range(len(indices)):
                for j in range(i + 1, len(indices)):
                    idx_a, idx_b = indices[i], indices[j]
                    if uf.find(idx_a) == uf.find(idx_b):
                        continue
                    if self._handle_context_compatible(
                        candidates[idx_a], candidates[idx_b], norm_handle
                    ):
                        uf.union(idx_a, idx_b)

        # Pass 2: Conservative soft merge signals
        name_strs = [self._extract_comparable_name(c) for c in candidates]
        name_token_lists = [self._tokenize(s) for s in name_strs]
        loc_token_sets = [self._extract_location_tokens(c.location_hint) for c in candidates]
        bio_token_sets = [
            self._extract_bio_tokens(c, set(name_token_lists[i]), loc_token_sets[i])
            for i, c in enumerate(candidates)
        ]

        for i in range(n):
            if not name_strs[i] or not loc_token_sets[i] or len(bio_token_sets[i]) < 2:
                continue
            for j in range(i + 1, n):
                if uf.find(i) == uf.find(j):
                    continue
                if not name_strs[j] or not loc_token_sets[j] or len(bio_token_sets[j]) < 2:
                    continue
                if self._soft_match(
                    name_strs[i],
                    name_token_lists[i],
                    loc_token_sets[i],
                    bio_token_sets[i],
                    name_strs[j],
                    name_token_lists[j],
                    loc_token_sets[j],
                    bio_token_sets[j],
                ):
                    uf.union(i, j)

        # Group clusters in deterministic first-appearance order
        clusters_by_root: dict[int, list[RawCandidate]] = {}
        for idx, cand in enumerate(candidates):
            root = uf.find(idx)
            clusters_by_root.setdefault(root, []).append(cand)

        consolidated: list[ConsolidatedProspect] = []
        for cluster_num, cluster in enumerate(clusters_by_root.values(), start=1):
            consolidated.append(
                self._consolidate_cluster(f"cand_{cluster_num}", cluster)
            )
        return consolidated

    # ------------------------------------------------------------------
    # Normalization helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_host(netloc: str) -> str:
        host = netloc.strip().lower()
        if ":" in host:
            host = host.split(":", 1)[0]
        for prefix in ("www.", "m.", "mobile."):
            if host.startswith(prefix):
                host = host[len(prefix) :]
                break
        if host == "twitter.com":
            host = "x.com"
        return host

    @classmethod
    def _normalize_url(cls, url: str) -> str:
        raw = url.strip()
        if not raw:
            return ""
        if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw):
            raw = f"https://{raw}"
        parsed = urlparse(raw)
        host = cls._normalize_host(parsed.netloc)
        if not host:
            return ""
        path = re.sub(r"/+", "/", parsed.path or "").rstrip("/")
        filtered_params = [
            (k.lower(), v)
            for k, v in parse_qsl(parsed.query, keep_blank_values=False)
            if k.lower() not in _TRACKING_QUERY_PARAMS
            and not k.lower().startswith("utm_")
            and (
                k.lower() in _MEANINGFUL_QUERY_PARAMS
                or path.endswith(".php")
                or host in {"youtube.com", "api.whatsapp.com"}
            )
        ]
        filtered_params.sort()
        query = urlencode(filtered_params)
        return urlunparse(("https", host, path.lower(), "", query, ""))

    @classmethod
    def _is_search_url(cls, url: str) -> bool:
        raw = url.strip()
        if not raw:
            return True
        parsed = urlparse(raw if "://" in raw else f"https://{raw}")
        host = cls._normalize_host(parsed.netloc)
        path = (parsed.path or "").lower()
        query_keys = {k.lower() for k, _ in parse_qsl(parsed.query)}

        if host in _SEARCH_HOSTS:
            if path in ("", "/", "/search", "/webhp") or "q" in query_keys:
                return True
            if host.endswith("googleusercontent.com") or host == "translate.google.com":
                return True

        if host.startswith("google.") and (path.startswith("/search") or "q" in query_keys):
            return True

        if (
            path.startswith("/search")
            or "/search/" in path
            or path.startswith("/results")
            or path.startswith("/pub/dir")
            or path.startswith("/explore")
        ):
            return True

        return False

    @classmethod
    def _is_generic_url(cls, url: str) -> bool:
        if cls._is_search_url(url):
            return True
        parsed = urlparse(url.strip() if "://" in url else f"https://{url.strip()}")
        host = cls._normalize_host(parsed.netloc)
        path = (parsed.path or "").rstrip("/").lower()
        if path in {"/privacy", "/privacy-policy", "/terms", "/terms-of-service", "/cookies", "/cookie-policy", "/login", "/signup"}:
            return True
        if host in _MAJOR_PLATFORM_HOSTS and (path in _GENERIC_PATHS or path.startswith("/intent/")):
            return True
        return False

    @staticmethod
    def _normalize_email(email: str) -> str:
        cleaned = email.strip().lower()
        if cleaned.startswith("mailto:"):
            cleaned = cleaned[7:].strip()
        if not cleaned or not _EMAIL_RE.match(cleaned):
            return ""
        if cleaned.startswith(_PLACEHOLDER_EMAIL_PREFIXES):
            return ""
        domain = cleaned.split("@", 1)[1]
        if domain in _PLACEHOLDER_EMAIL_DOMAINS:
            return ""
        return cleaned

    @staticmethod
    def _normalize_phone(phone: str) -> str:
        cleaned = phone.strip()
        if cleaned.lower().startswith("tel:"):
            cleaned = cleaned[4:].strip()
        digits = re.sub(r"\D", "", cleaned)
        if digits.startswith("00") and len(digits) > 9:
            digits = digits[2:]
        if 7 <= len(digits) <= 15:
            return digits
        return ""

    @classmethod
    def _normalize_whatsapp_key(cls, raw_wa: str) -> tuple[str, str]:
        cleaned = raw_wa.strip()
        if not cleaned:
            return "", ""
        if re.fullmatch(r"[+\d\s().-]+", cleaned):
            digits = cls._normalize_phone(cleaned)
            return (f"wa:{digits}", digits) if digits else ("", "")

        parsed = urlparse(cleaned if "://" in cleaned else f"https://{cleaned}")
        host = cls._normalize_host(parsed.netloc)
        path = (parsed.path or "").strip("/")
        params = dict(parse_qsl(parsed.query))

        if host == "wa.me":
            digits = cls._normalize_phone(path.split("/", 1)[0])
            if digits:
                return f"wa:{digits}", digits
        elif host in {"api.whatsapp.com", "whatsapp.com"} and "phone" in params:
            digits = cls._normalize_phone(params["phone"])
            if digits:
                return f"wa:{digits}", digits
        elif host == "chat.whatsapp.com" and path:
            invite = path.split("/", 1)[0].lower()
            if invite:
                return f"wa_chat:{invite}", ""

        norm = cls._normalize_url(cleaned)
        return (f"wa_url:{norm}", "") if norm else ("", "")

    @classmethod
    def _format_whatsapp_url(cls, raw_wa: str) -> str:
        cleaned = raw_wa.strip()
        if not cleaned:
            return ""
        key, digits = cls._normalize_whatsapp_key(cleaned)
        if digits:
            return f"https://wa.me/{digits}"
        if key.startswith("wa_chat:"):
            invite = cleaned.rstrip("/").split("/")[-1]
            return f"https://chat.whatsapp.com/{invite}"
        if cleaned.startswith(("http://", "https://")):
            return cleaned
        return f"https://{cleaned}"

    @staticmethod
    def _normalize_handle(handle: str | None) -> str:
        if not handle:
            return ""
        norm = handle.strip().lstrip("@").lower()
        if len(norm) < 4 or norm in GENERIC_HANDLES:
            return ""
        return norm

    # ------------------------------------------------------------------
    # Name, location, and soft-match helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return _TOKEN_RE.findall(text.lower())

    @classmethod
    def _extract_comparable_name(cls, cand: RawCandidate) -> str:
        raw = (cand.display_name or "").strip()
        if not raw:
            title = _TITLE_PLATFORM_SUFFIX_RE.sub("", cand.title).strip()
            parts = _TITLE_SPLIT_RE.split(title, maxsplit=1)
            raw = parts[0].strip() if parts else ""
        if not raw:
            return ""
        raw_clean = raw.lstrip("@").strip()
        tokens = cls._tokenize(raw_clean)
        if not tokens:
            return ""
        norm = " ".join(tokens)
        if norm in GENERIC_HANDLES or norm in {
            "linkedin",
            "youtube",
            "instagram",
            "facebook",
            "threads",
            "google",
        }:
            return ""
        return norm

    @classmethod
    def _extract_location_tokens(cls, location_hint: str | None) -> set[str]:
        if not location_hint:
            return set()
        lowered = location_hint.strip().lower()
        for phrase, alias in _LOCATION_ALIASES.items():
            lowered = re.sub(rf"\b{re.escape(phrase)}\b", alias, lowered)
        tokens = {
            tok
            for tok in _TOKEN_RE.findall(lowered)
            if len(tok) >= 2 and tok not in {"in", "at", "of", "the", "area", "metro", "city"}
        }
        return tokens

    @classmethod
    def _extract_bio_tokens(
        cls,
        cand: RawCandidate,
        name_tokens: set[str],
        loc_tokens: set[str],
    ) -> set[str]:
        combined = f"{cand.title} {cand.snippet}"
        tokens = set()
        for tok in _TOKEN_RE.findall(combined.lower()):
            if (
                len(tok) >= 4
                and not tok.isdigit()
                and tok not in _STOPWORDS
                and tok not in name_tokens
                and tok not in loc_tokens
            ):
                tokens.add(tok)
        return tokens

    @classmethod
    def _handle_context_compatible(
        cls,
        cand_a: RawCandidate,
        cand_b: RawCandidate,
        norm_handle: str,
    ) -> bool:
        name_a = cls._extract_comparable_name(cand_a)
        name_b = cls._extract_comparable_name(cand_b)
        tokens_a = set(name_a.split()) if name_a else set()
        tokens_b = set(name_b.split()) if name_b else set()

        loc_a = cls._extract_location_tokens(cand_a.location_hint)
        loc_b = cls._extract_location_tokens(cand_b.location_hint)

        loc_compatible = False
        loc_conflict = False
        if loc_a and loc_b:
            if loc_a & loc_b:
                loc_compatible = True
            else:
                loc_conflict = True

        name_compatible = False
        name_conflict = False
        handle_alnum = re.sub(r"[^a-z0-9]", "", norm_handle)

        if name_a and name_b:
            sim = SequenceMatcher(None, name_a, name_b).ratio()
            if sim >= 0.72 or (tokens_a & tokens_b):
                name_compatible = True
            elif (
                re.sub(r"[^a-z0-9]", "", name_a) == handle_alnum
                and len(tokens_b) >= 1
                and all(t in handle_alnum for t in tokens_b if len(t) >= 3)
            ) or (
                re.sub(r"[^a-z0-9]", "", name_b) == handle_alnum
                and len(tokens_a) >= 1
                and all(t in handle_alnum for t in tokens_a if len(t) >= 3)
            ):
                name_compatible = True
            else:
                name_conflict = True
        elif name_a and not name_b:
            if len(tokens_a) >= 1 and all(t in handle_alnum for t in tokens_a if len(t) >= 3):
                name_compatible = True
        elif name_b and not name_a:
            if len(tokens_b) >= 1 and all(t in handle_alnum for t in tokens_b if len(t) >= 3):
                name_compatible = True

        if name_conflict or loc_conflict:
            return False
        return name_compatible or loc_compatible

    @staticmethod
    def _soft_match(
        name_a: str,
        tokens_a: list[str],
        loc_a: set[str],
        bio_a: set[str],
        name_b: str,
        tokens_b: list[str],
        loc_b: set[str],
        bio_b: set[str],
    ) -> bool:
        if not (loc_a & loc_b):
            return False

        if len(bio_a & bio_b) < 2:
            return False

        set_a = set(tokens_a)
        set_b = set(tokens_b)
        union_len = len(set_a | set_b)
        jaccard = (len(set_a & set_b) / union_len) if union_len else 0.0
        seq_ratio = SequenceMatcher(None, name_a, name_b).ratio()
        return max(jaccard, seq_ratio) >= 0.90

    # ------------------------------------------------------------------
    # Cluster consolidation
    # ------------------------------------------------------------------

    @classmethod
    def _pick_best_display_name(cls, cluster: list[RawCandidate]) -> str:
        def _score_candidate(cand: RawCandidate) -> tuple[int, int, int, int]:
            prio = _PLATFORM_NAME_PRIORITY.get(cand.profile_platform, 99)
            raw_disp = (cand.display_name or "").strip()
            norm_handle = (cand.handle or "").strip().lstrip("@").lower()
            is_real_display = bool(
                raw_disp
                and not raw_disp.startswith("@")
                and "@" not in raw_disp
                and raw_disp.lower() != norm_handle
            )
            has_multi_word = 1 if (" " in raw_disp and any(c.isalpha() for c in raw_disp)) else 0
            return (
                1 if is_real_display else 0,
                has_multi_word,
                -prio,
                len(raw_disp),
            )

        best_disp_cand = max(cluster, key=_score_candidate)
        best_score = _score_candidate(best_disp_cand)
        if best_score[0] == 1 and best_disp_cand.display_name:
            return best_disp_cand.display_name.strip()

        # Fallback: extract cleaned name from best title
        sorted_by_prio = sorted(
            cluster,
            key=lambda c: _PLATFORM_NAME_PRIORITY.get(c.profile_platform, 99),
        )
        for cand in sorted_by_prio:
            title = _TITLE_PLATFORM_SUFFIX_RE.sub("", cand.title).strip()
            parts = _TITLE_SPLIT_RE.split(title, maxsplit=1)
            candidate_name = parts[0].strip() if parts else ""
            if candidate_name and len(candidate_name) >= 2:
                return candidate_name

        if best_disp_cand.display_name and best_disp_cand.display_name.strip():
            return best_disp_cand.display_name.strip()

        for cand in sorted_by_prio:
            if cand.handle and cand.handle.strip():
                return cand.handle.strip()

        return sorted_by_prio[0].title.strip() or "Unknown Prospect"

    @classmethod
    def _pick_best_location(cls, cluster: list[RawCandidate]) -> str | None:
        candidates_with_loc = [
            c for c in cluster if c.location_hint and c.location_hint.strip()
        ]
        if not candidates_with_loc:
            return None

        def _loc_score(cand: RawCandidate) -> tuple[int, int, int]:
            loc = cand.location_hint.strip()  # type: ignore[union-attr]
            parts_count = len([p for p in loc.split(",") if p.strip()])
            prio = _PLATFORM_NAME_PRIORITY.get(cand.profile_platform, 99)
            return (parts_count, len(loc), -prio)

        best = max(candidates_with_loc, key=_loc_score)
        return best.location_hint.strip()  # type: ignore[union-attr]

    @classmethod
    def _build_social_links(cls, cluster: list[RawCandidate]) -> list[SocialLink]:
        links: list[SocialLink] = []
        seen_keys: set[str] = set()

        def _add_link(platform: PlatformName, raw_link: str, dedup_key: str) -> None:
            if not raw_link or not dedup_key or dedup_key in seen_keys:
                return
            seen_keys.add(dedup_key)
            links.append(SocialLink(platform=platform, link=raw_link))

        for cand in cluster:
            url = cand.url.strip()
            if url and not cls._is_search_url(url):
                norm = cls._normalize_url(url)
                if norm:
                    _add_link(cand.profile_platform, url, f"url:{norm}")

            for social in cand.outbound_links:
                out_raw = social.link.strip()
                if not out_raw:
                    continue
                lower = out_raw.lower()
                if lower.startswith("mailto:"):
                    norm_email = cls._normalize_email(out_raw[7:])
                    if norm_email:
                        _add_link("Email", f"mailto:{norm_email}", f"email:{norm_email}")
                    continue
                if lower.startswith("tel:"):
                    norm_phone = cls._normalize_phone(out_raw[4:])
                    if norm_phone:
                        _add_link("Phone", f"tel:+{norm_phone}", f"phone:{norm_phone}")
                    continue
                if cls._is_search_url(out_raw) or cls._is_generic_url(out_raw):
                    continue
                norm_out = cls._normalize_url(out_raw)
                if norm_out:
                    _add_link(social.platform, out_raw, f"url:{norm_out}")

            for raw_email in cand.emails:
                norm_email = cls._normalize_email(raw_email)
                if norm_email:
                    _add_link("Email", f"mailto:{norm_email}", f"email:{norm_email}")

            for raw_wa in cand.whatsapp_links:
                wa_key, _ = cls._normalize_whatsapp_key(raw_wa)
                wa_url = cls._format_whatsapp_url(raw_wa)
                if wa_key and wa_url:
                    norm_wa_url = cls._normalize_url(wa_url)
                    dedup_key = f"url:{norm_wa_url}" if norm_wa_url else f"wa:{wa_key}"
                    _add_link("WhatsApp", wa_url, dedup_key)

            for raw_phone in cand.phones:
                norm_phone = cls._normalize_phone(raw_phone)
                if norm_phone:
                    _add_link("Phone", f"tel:+{norm_phone}", f"phone:{norm_phone}")

        return links

    @staticmethod
    def _collect_evidence_snippets(cluster: list[RawCandidate], limit: int = 5) -> list[str]:
        snippets: list[str] = []
        seen: set[str] = set()
        for cand in cluster:
            title = " ".join(cand.title.split())
            snippet = " ".join(cand.snippet.split())
            if title and snippet:
                combined = f"{title} — {snippet}"
            else:
                combined = title or snippet
            if not combined:
                continue
            if len(combined) > 300:
                combined = combined[:297].rstrip() + "..."
            key = combined.lower()
            if key in seen:
                continue
            seen.add(key)
            snippets.append(combined)
            if len(snippets) >= limit:
                break
        return snippets

    @staticmethod
    def _collect_unique_handles(cluster: list[RawCandidate]) -> list[str]:
        handles: list[str] = []
        seen: set[str] = set()
        for cand in cluster:
            if not cand.handle:
                continue
            cleaned = cand.handle.strip()
            if not cleaned:
                continue
            key = cleaned.lstrip("@").lower()
            if key in seen:
                continue
            seen.add(key)
            handles.append(cleaned)
        return handles

    @classmethod
    def _consolidate_cluster(
        cls,
        candidate_id: str,
        cluster: list[RawCandidate],
    ) -> ConsolidatedProspect:
        return ConsolidatedProspect(
            candidate_id=candidate_id,
            name=cls._pick_best_display_name(cluster),
            location=cls._pick_best_location(cluster),
            social_links=cls._build_social_links(cluster),
            evidence_snippets=cls._collect_evidence_snippets(cluster, limit=5),
            handles=cls._collect_unique_handles(cluster),
        )
