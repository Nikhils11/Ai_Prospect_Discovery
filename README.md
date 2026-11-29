# AI-Powered Multi-Platform Prospect Discovery API

A FastAPI service that interprets natural-language prospect discovery queries, discovers public profiles across multiple online platforms using authorized search and platform APIs, extracts publicly listed contact details (`Email`, `WhatsApp`, `Phone`), consolidates duplicate profiles belonging to the same individual or business, and evaluates relevance using **Google Gemini `gemini-2.5-flash-lite`** (with automatic fallback to **`gemini-2.5-flash`**, plus optional OpenAI support).

---

## Table of Contents
1. [Architecture & Processing Flow](#architecture--processing-flow)
2. [Supported Platforms & Limitations](#supported-platforms--limitations)
3. [Setup & Running Locally](#setup--running-locally)
4. [API Usage & Sample Payloads](#api-usage--sample-payloads)
5. [Practical Test Queries](#practical-test-queries)
6. [LLM Platform & Model Research (Cost, Speed & Accuracy)](#llm-platform--model-research-cost-speed--accuracy)
7. [Running Automated Tests](#running-automated-tests)

---

## Architecture & Processing Flow

```text
User Query (POST /prospect-discovery)
    │
    ▼
[1] Input Validation & TTL Response Cache
    │
    ▼
[2] Query Understanding (Gemini gemini-2.5-flash-lite -> fallback gemini-2.5-flash)
    │  Extracts: interest, audience, city/state/country, target_type, keywords
    ▼
[3] Deterministic Platform Query Generation + Concurrent Fan-Out
    │  ├── Google (open personal/business sites & contact pages)
    │  ├── LinkedIn (public /in & /company profiles)
    │  ├── X (public profiles; optional X API v2)
    │  ├── YouTube (YouTube Data API v3 + search fallback)
    │  ├── Instagram (public profile URLs)
    │  ├── Facebook (public profiles & pages)
    │  ├── Threads (public profiles)
    │  └── WhatsApp (public wa.me / api.whatsapp.com links)
    ▼
[4] Normalization, Validation & Open-Web Contact Extraction
    │  ├── URL canonicalization & blocklist/noise filtering
    │  ├── Snippet & open-HTML parsing (httpx + BeautifulSoup)
    │  └── Email, E.164 Phone (phonenumbers), WhatsApp & outbound social links
    ▼
[5] Union-Find Entity Resolution (Deduplication)
    │  Hard signals: canonical URL, email/phone/WhatsApp, outbound link overlap, handle+context
    │  Soft signals: high name similarity + matching location + bio token overlap
    ▼
[6] Deterministic Pre-Filter + Batched LLM Relevance Judge
    │  Single batched structured JSON call verifies interest/location/audience fit
    ▼
Structured JSON Response (Pydantic validated)
```

---

## Supported Platforms & Limitations

| Platform | Discovery Method | Limitations & Compliance Notes |
|---|---|---|
| **Google** | Google Custom Search JSON API + safe open-web HTML parsing | Never returns `google.com/search` URLs; only discovered public personal/business pages. |
| **LinkedIn** | Indexed public profile discovery (`site:linkedin.com/in`, `/company`) | LinkedIn has no open public prospect-search API and gates direct scraping behind login walls; only publicly indexed metadata is used. |
| **X** | Indexed public profile discovery (`site:x.com`, `twitter.com` -> `x.com`) + optional X API v2 | X API v2 user search requires paid tier; web search index is used by default, excluding `/status/` posts. |
| **YouTube** | Official **YouTube Data API v3** (`search.list` + `channels.list`) with web search fallback | Provides reliable channel URLs, descriptions, and country hints when `YOUTUBE_API_KEY` is configured. |
| **Instagram** | Indexed public profile discovery (`site:instagram.com`) | Meta does not offer an open people-discovery API; login-walled HTML is never fetched/bypassed. |
| **Facebook** | Indexed public profile/page discovery (`site:facebook.com`) | Subject to public search indexing; `/posts/`, `/groups/`, `/events/`, and `/watch/` URLs are excluded. |
| **Threads** | Indexed public profile discovery (`site:threads.net` / `threads.com`) | Normalizes `threads.com` to `threads.net`; excludes `/post/` URLs. |
| **WhatsApp** | Indexed `wa.me/` & `api.whatsapp.com` links + open-web `wa.me/` extraction | Discovers only publicly published WhatsApp business/contact links. |
| **Email / Phone** | Deterministic extraction from search snippets and open non-walled web pages | Validated via syntax/domain rules and `phonenumbers` (E.164). Never guessed or fabricated. |

---

## Setup & Running Locally

### 1. Prerequisites
- Python 3.11+ (tested on Python 3.13)
- A **Google Gemini API Key** (`gemini-2.5-flash-lite` / `gemini-2.5-flash` access; or set `LLM_PROVIDER=openai` with an OpenAI API key)
- A **Google Custom Search JSON API Key** and **Programmable Search Engine ID (`CX`)** (or `SERPER_API_KEY` / `TAVILY_API_KEY`)
- *(Optional)* A **YouTube Data API v3 Key** for direct channel metadata lookup

### 2. Installation

```bash
git clone <your-public-repo-url>
cd ai-prospect-discovery

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Environment Configuration

```bash
cp .env.example .env
```

Edit `.env` with your credentials:

```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=AIza...
GEMINI_PRIMARY_MODEL=gemini-2.5-flash-lite
GEMINI_FALLBACK_MODEL=gemini-2.5-flash

SEARCH_BACKEND=google_cse
GOOGLE_CSE_API_KEY=AIza...
GOOGLE_CSE_CX=...

# Optional
YOUTUBE_API_KEY=
X_BEARER_TOKEN=
APP_PORT=4000
```

> **Security:** Never commit `.env` or API keys. `.gitignore` excludes `.env` and `.venv/`.

### 4. Start the FastAPI Server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 4000
```

- API Endpoint: `POST http://localhost:4000/prospect-discovery`
- Interactive Swagger Docs: `http://localhost:4000/docs`
- Health Check: `GET http://localhost:4000/health`

---

## API Usage & Sample Payloads

### Request

```bash
curl -X POST http://localhost:4000/prospect-discovery \
  -H "Content-Type: application/json" \
  -d '{"query": "Football lovers in Washington DC in USA"}'
```

### Sample Success Response (`200 OK`)

```json
{
  "success": true,
  "query": "Football lovers in Washington DC in USA",
  "total_prospects": 1,
  "prospects": [
    {
      "name": "John Smith",
      "location": "Washington DC, USA",
      "social_link": [
        {
          "platform": "LinkedIn",
          "link": "https://www.linkedin.com/in/johnsmithdc"
        },
        {
          "platform": "Instagram",
          "link": "https://www.instagram.com/johnsmithdc/"
        },
        {
          "platform": "Email",
          "link": "mailto:john@dcfootball.org"
        }
      ]
    }
  ]
}
```

### Sample Error Responses

- **Empty / Malformed Request (`422 Unprocessable Entity`):**
```json
{
  "success": false,
  "query": null,
  "error": "validation_error",
  "detail": "Value error, Query must contain at least 3 non-whitespace characters."
}
```

- **Invalid / Non-Prospect Query (`400 Bad Request`):**
```json
{
  "success": false,
  "query": "asdfghjkl 12345",
  "error": "invalid_query",
  "detail": "Query does not express a valid prospect discovery intent."
}
```

---

## Practical Test Queries

The query understanding and discovery pipeline is designed dynamically for all five benchmark queries (and general queries):

1. `Football lovers in Washington DC in USA`
2. `Digital marketing agency owners in New York USA`
3. `Startup founders in London UK`
4. `Cricket lovers in Ahmedabad India`
5. `Restaurant owners in Dubai UAE`

---

## Live Test Results & Logs

### 1. `Startup founders in London UK` — Response & Server Logs

**Response (`200 OK`):**
```json
{
  "success": true,
  "query": "Startup founders in London UK",
  "total_prospects": 5,
  "prospects": [
    {
      "name": "Sara Green Brodersen",
      "location": "London Area, United Kingdom",
      "social_link": [
        {
          "platform": "LinkedIn",
          "link": "https://uk.linkedin.com/in/saragreenbrodersen"
        }
      ]
    },
    {
      "name": "Neil Cocker",
      "location": "London Area, United Kingdom",
      "social_link": [
        {
          "platform": "LinkedIn",
          "link": "https://uk.linkedin.com/in/neilcocker"
        }
      ]
    },
    {
      "name": "Steve Procter",
      "location": "London Area, United Kingdom",
      "social_link": [
        {
          "platform": "LinkedIn",
          "link": "https://uk.linkedin.com/in/stephencharlesprocter"
        }
      ]
    },
    {
      "name": "Tom Bryan",
      "location": "London Area, United Kingdom",
      "social_link": [
        {
          "platform": "LinkedIn",
          "link": "https://uk.linkedin.com/in/tomofcourse"
        }
      ]
    },
    {
      "name": "Stuart M.",
      "location": "London, England, United Kingdom",
      "social_link": [
        {
          "platform": "LinkedIn",
          "link": "https://uk.linkedin.com/in/stuartmegarry"
        }
      ]
    }
  ]
}
```

**Execution Logs (API keys redacted):**
```text
2026-11-29 18:13:08,083 | INFO | google_genai.models | AFC is enabled with max remote calls: 10.
2026-11-29 18:13:26,546 | INFO | httpx2 | HTTP Request: POST https://generativelanguage.googleapis.com/v1/models/gemini-3.8-flash:generateContent "HTTP/1.1 504 Gateway Timeout"
2026-11-29 18:13:26,547 | WARNING | app.services.llm_service | Transient error from model gemini-3.8-flash (ServerError); retrying in 0.5s.
2026-11-29 18:13:28,990 | WARNING | app.services.llm_service | Model gemini-3.8-flash failed during structured parse: 503 UNAVAILABLE.
2026-11-29 18:13:29,981 | INFO | httpx2 | HTTP Request: POST https://generativelanguage.googleapis.com/v1/models/gemini-3.5-flash-lite:generateContent "HTTP/1.1 200 OK"
2026-11-29 18:13:32,238 | INFO | httpx | HTTP Request: GET https://www.googleapis.com/youtube/v3/search?part=snippet&type=channel&q=Startups+London&maxResults=5&key=<REDACTED> "HTTP/1.1 200 OK"
2026-11-29 18:13:34,722 | INFO | httpx | HTTP Request: POST https://google.serper.dev/search "HTTP/1.1 200 OK"
2026-11-29 18:13:46,838 | WARNING | app.services.search_service | Platform adapter 'WhatsApp' timed out after 15.0s.
2026-11-29 18:13:46,838 | INFO | app.services.prospect_service | Platform discovery statuses for 'Startup founders in London UK': {'Google': 'ok (5 unique / 5 raw)', 'LinkedIn': 'ok (5 unique / 5 raw)', 'X': 'ok (5 unique / 5 raw)', 'YouTube': 'ok (5 unique / 5 raw)', 'Instagram': 'ok (0 unique / 0 raw)', 'Facebook': 'ok (5 unique / 5 raw)', 'Threads': 'ok (1 unique / 1 raw)', 'WhatsApp': 'timeout (15.0s)'}
2026-11-29 18:14:24,095 | WARNING | app.services.llm_service | Model gemini-3.8-flash failed during structured parse: 504 DEADLINE_EXCEEDED.
2026-11-29 18:14:29,433 | INFO | httpx2 | HTTP Request: POST https://generativelanguage.googleapis.com/v1/models/gemini-3.5-flash-lite:generateContent "HTTP/1.1 200 OK"
2026-11-29 18:14:29,709 | INFO | app.services.prospect_service | Discovery completed for 'Startup founders in London UK': raw=26 enriched=25 consolidated=25 filtered=25 final=5 tokens=(in:2895, out:2472, primary:4, fallback:2)
```

### 2. `Digital marketing agency owners in New York USA` — Multi-Platform & Contact Extraction

```json
{
  "success": true,
  "query": "Digital marketing agency owners in New York USA",
  "total_prospects": 8,
  "prospects": [
    {
      "name": "Cybernext",
      "location": "New York, USA",
      "social_link": [
        { "platform": "Google", "link": "https://cybernext.io/us/locations/new-york" }
      ]
    },
    {
      "name": "Omar Kandil",
      "location": "New York, USA",
      "social_link": [
        { "platform": "X", "link": "https://x.com/omarkandil_" }
      ]
    },
    {
      "name": "Digital Marketing Agency in New York",
      "location": "NYC, USA",
      "social_link": [
        { "platform": "YouTube", "link": "https://www.youtube.com/@digitalmarketingagencyinne1103" },
        { "platform": "Email", "link": "mailto:shalabh.mishra@gmail.com" },
        { "platform": "Phone", "link": "tel:+919212306116" }
      ]
    },
    {
      "name": "Ebrandz",
      "location": "New York, NY",
      "social_link": [
        { "platform": "Facebook", "link": "https://www.facebook.com/eBrandzInc" }
      ]
    }
  ]
}
```

---

## LLM Platform & Model Research (Cost, Speed & Accuracy)

### A. LLM Platform Comparison

All token prices below reflect published provider API pricing (USD per 1M tokens) as of November 2026:

| Criteria | OpenAI (`gpt-5-nano`) | OpenAI (`gpt-5-mini`) | Google (`gemini-3.1-flash-lite`) | Anthropic (`claude-haiku-5.5`) | Groq (`openai/gpt-oss-120b`) |
|---|---|---|---|---|---|
| **API Input Cost** | **$0.05 / 1M** *(cached $0.005–0.01)* | $0.25 / 1M *(cached $0.025)* | $0.25 / 1M *(Free tier available)* | $0.10 / 1M *(≤100K prompt)* | $0.15 / 1M |
| **API Output Cost** | **$0.40 / 1M** | $2.00 / 1M | $1.50 / 1M | $0.50 / 1M | $0.60 / 1M |
| **Response Speed** | Fast *(estimated ~1–2s with `reasoning.effort="minimal"`)* | Moderate *(estimated ~2–4s)* | Very fast *(low-latency Lite tier)* | Fast *(low-latency tier; filter `<thinking>` if enabled)* | **~500 tokens/sec** *(reported LPU throughput)* |
| **Accuracy (Intent & Relevance)** | High for structured extraction & binary relevance | Very high on ambiguous entity/location edge cases | High for classification & lightweight extraction | High for triage & strict schema tasks | Strong general open-weight reasoning |
| **Context Window** | 400K | 128K–272K | 1M | 1M | 128K (131K) |
| **JSON Support** | Native Strict Structured Outputs (`responses.parse`) | Native Strict Structured Outputs (`responses.parse`) | Native `response_mime_type` + Pydantic `response_schema` | Constrained decoding (`json_schema`) | Native Structured Outputs |
| **Suitability** | **Primary Choice** (lowest paid cost + strict Pydantic) | **Fallback Choice** (higher reasoning capacity) | Strong alternative (especially for zero-cost prototyping) | Strong alternative | Best if ultra-low latency is primary |

> *Distinction:* Pricing, context windows, and Groq LPU throughput figures come from provider documentation; per-request latency and token counts below are **estimated** for our 2-call pipeline and should be measured against live traffic with your API key.

### B. Cost Optimization Strategies Implemented

1. **Maximum 2 LLM Calls per Uncached Request**:
   - Call 1 (`QueryService`): Extracts intent, location, and search keywords (`reasoning={"effort": "minimal"}`).
   - Call 2 (`RelevanceService`): Evaluates up to 30 consolidated candidates in **one batched JSON call** (`reasoning={"effort": "low"}`) instead of 1 call per profile.
2. **Deterministic Processing Everywhere Else (0 Tokens)**:
   - Platform query templates are built deterministically in Python.
   - HTML parsing, email/phone/WhatsApp extraction (`BeautifulSoup` + `phonenumbers`), URL validation, and Union-Find deduplication run without LLM calls.
   - Non-prospect domains/titles (Wikipedia, news, job boards, `"Top 10 ..."` listicles) are dropped in `pre_filter_candidates()` before calling the LLM.
3. **Multi-Layer TTL Caching**:
   - `QueryService`, `GoogleCustomSearchBackend`, and `ProspectDiscoveryService` use `cachetools.TTLCache` to avoid redundant LLM and search API calls.

### C. Final LLM Recommendation

- **Default Runtime Provider (Free-Tier Friendly):** **Google Gemini** (`gemini-2.5-flash-lite` primary → `gemini-2.5-flash` fallback, or `gemini-3.5-flash-lite` via `GEMINI_PRIMARY_MODEL`) using native `google-genai` structured JSON schema outputs.
- **Recommended Paid Production Option:** **OpenAI `gpt-5-nano`** primary → **`gpt-5-mini`** fallback (enable by setting `LLM_PROVIDER=openai` and `OPENAI_API_KEY`).
- **Estimated Token Usage per Uncached Request:**
  - Query Understanding: ~400 input / ~200 output tokens
  - Batched Relevance Evaluation (20–30 candidates): ~2,600 input / ~600 output tokens
  - **Total Estimated Usage:** **~3,000 input + ~800 output tokens**
- **Estimated API Cost per Discovery Request (`gpt-5-nano`):**
  - Input: `3,000 × $0.05 / 1,000,000 = $0.00015`
  - Output: `800 × $0.40 / 1,000,000 = $0.00032`
  - **Total:** **~$0.00047 per request** (~2,100 uncached requests per $1)
- **Estimated LLM Response Time:** ~1.5–3.5 seconds total across both calls (excluded from cached hits).
- **Rationale:** Supporting Google Gemini out of the box enables zero-cost prototyping and free-tier live testing with Pydantic `response_schema` guarantees, while `LLM_PROVIDER=openai` (`gpt-5-nano` → `gpt-5-mini`) offers the lowest paid-tier cost with native `responses.parse()` schema enforcement.

---

## Running Automated Tests

All unit and endpoint integration tests use mocked LLM/search/HTTP transports so they run deterministically offline:

```bash
pytest -v
```
