"""Search-result verification and official-website ranking (prevents blind #1-link clicks)."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Callable, Optional
from urllib.parse import parse_qs, quote_plus, urlparse

import httpx
from bs4 import BeautifulSoup
from ddgs import DDGS

NON_OFFICIAL_DOMAINS: set[str] = {
    "wikipedia.org",
    "wikidata.org",
    "facebook.com",
    "instagram.com",
    "twitter.com",
    "x.com",
    "youtube.com",
    "linkedin.com",
    "reddit.com",
    "quora.com",
    "play.google.com",
    "apps.apple.com",
    "justdial.com",
    "sulekha.com",
    "trustpilot.com",
    "mouthshut.com",
    "ambitionbox.com",
    "glassdoor.com",
    "crunchbase.com",
    "bloomberg.com",
    "forbes.com",
    "imdb.com",
}

_LOW_TRUST_DOMAIN_TOKENS = ("coupon", "promo", "discount", "review", "wiki", "scam", "complaints", "support-number")
_MULTI_PART_TLDS = {"co.in", "org.in", "net.in", "co.uk", "org.uk", "com.au", "co.jp"}

_SHARED_HTTP_CLIENT: Optional[httpx.AsyncClient] = None


def _get_http_client() -> httpx.AsyncClient:
    """Reuse pooled TLS connections across search calls."""
    global _SHARED_HTTP_CLIENT
    if _SHARED_HTTP_CLIENT is None or _SHARED_HTTP_CLIENT.is_closed:
        _SHARED_HTTP_CLIENT = httpx.AsyncClient(
            timeout=4.0,
            follow_redirects=True,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                )
            },
        )
    return _SHARED_HTTP_CLIENT


@dataclass
class SearchCandidate:
    """Scored web search candidate for official-site verification."""

    title: str
    url: str
    domain: str
    base_domain: str
    snippet: str
    score: float = 0.0
    notes: list[str] = field(default_factory=list)


def extract_base_domain(host: str) -> str:
    """Extract registered domain (e.g., 'in.bookmyshow.com' -> 'bookmyshow.com')."""
    clean = host.lower().split(":")[0].lstrip("www.")
    parts = [p for p in clean.split(".") if p]
    if len(parts) <= 2:
        return ".".join(parts)
    tail2 = ".".join(parts[-2:])
    if tail2 in _MULTI_PART_TLDS and len(parts) >= 3:
        return ".".join(parts[-3:])
    return tail2


def _domain_stem(base_domain: str) -> str:
    return base_domain.split(".")[0] if base_domain else ""


def decode_bing_redirect_url(raw_href: str) -> str:
    """Decode Bing tracking URLs (`bing.com/ck/a?...&u=a1<b64>`) directly without extra HTTP hops."""
    if not raw_href.startswith(("http://", "https://")):
        return ""
    parsed = urlparse(raw_href)
    if "bing.com" not in parsed.netloc.lower() or "/ck/a" not in parsed.path:
        return raw_href
    u_vals = parse_qs(parsed.query).get("u")
    if not u_vals:
        return raw_href
    token = u_vals[0]
    if token.startswith("a1"):
        b64 = token[2:]
        padded = b64 + "=" * (-len(b64) % 4)
        try:
            decoded = base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8", errors="ignore")
            if decoded.startswith(("http://", "https://")):
                return decoded
        except Exception:
            pass
    return raw_href


def score_candidate(
    title: str,
    url: str,
    snippet: str,
    intended_site: str,
    task_context: str = "",
) -> SearchCandidate:
    """Score a search result on authenticity, domain similarity, and task relevance."""
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    base = extract_base_domain(host)
    stem = _domain_stem(base)
    path = parsed.path or "/"

    notes: list[str] = []
    score = 0.0

    brand = "".join(ch for ch in intended_site.lower() if ch.isalnum())
    site_words = [w for w in intended_site.lower().replace("-", " ").split() if len(w) > 1]

    sim_base = SequenceMatcher(None, brand, stem).ratio() if brand and stem else 0.0
    sim_full = SequenceMatcher(None, brand, base.replace(".", "")).ratio() if brand and base else 0.0
    dom_sim = max(sim_base, sim_full)

    if brand and brand in host.replace(".", ""):
        score += 4.0
        notes.append("exact brand in domain")
    elif dom_sim >= 0.72:
        score += 3.5 * dom_sim
        notes.append(f"strong domain match ({dom_sim:.2f})")
    elif dom_sim >= 0.5:
        score += 1.5 * dom_sim
    else:
        score -= 1.0

    explicit_non_official = any(w in base for w in site_words)
    if base in NON_OFFICIAL_DOMAINS and not explicit_non_official:
        score -= 5.0
        notes.append(f"non-official site ({base})")

    if any(tok in host for tok in _LOW_TRUST_DOMAIN_TOKENS) and not explicit_non_official:
        score -= 3.0
        notes.append("low-trust/aggregator token in host")

    if parsed.scheme == "https":
        score += 0.6
    elif parsed.scheme != "http":
        score -= 5.0

    depth = len([p for p in path.split("/") if p])
    if depth == 0:
        score += 1.5
        notes.append("official homepage")
    elif depth <= 2:
        score += 0.6
    else:
        score -= 0.4 * (depth - 2)

    haystack = f"{title} {snippet}".lower()
    ctx_tokens = [
        w
        for w in task_context.lower().replace(",", " ").split()
        if len(w) >= 3 and w not in {"the", "and", "for", "with", "using", "from", "into"}
    ]
    matched_ctx = sum(1 for tok in dict.fromkeys(ctx_tokens) if tok in haystack)
    if matched_ctx:
        score += min(2.5, matched_ctx * 0.7)
        notes.append(f"matches {matched_ctx} task keyword(s)")

    return SearchCandidate(
        title=title.strip(),
        url=url.strip(),
        domain=host,
        base_domain=base,
        snippet=snippet.strip()[:220],
        score=round(score, 2),
        notes=notes,
    )


async def _bing_html_search(query: str, max_results: int) -> list[dict[str, Any]]:
    """Fast direct Bing HTML search (~1-2.5s) using pooled keep-alive HTTP client."""
    client = _get_http_client()
    resp = await client.get(f"https://www.bing.com/search?q={quote_plus(query)}")
    if resp.status_code != 200:
        return []

    soup = BeautifulSoup(resp.text, "lxml")
    rows: list[dict[str, Any]] = []
    for li in soup.select("li.b_algo"):
        link = li.select_one("h2 a")
        if link is None:
            continue
        href = decode_bing_redirect_url(str(link.get("href") or ""))
        if not href.startswith(("http://", "https://")):
            continue
        title = link.get_text(" ", strip=True)
        cap = li.select_one(".b_caption p")
        body = cap.get_text(" ", strip=True) if cap is not None else ""
        rows.append({"title": title, "href": href, "body": body})
        if len(rows) >= max_results:
            break
    return rows


def _ddgs_search_sync(query: str, max_results: int) -> list[dict[str, Any]]:
    """Fallback DDGS search with tight 3s timeout."""
    for backend in ("duckduckgo", "auto"):
        try:
            results = DDGS(timeout=3).text(query, max_results=max_results, backend=backend)
            if results:
                return list(results)
        except Exception:
            continue
    return []


async def find_official_site_candidates(
    site_name: str,
    task_context: str = "",
    max_results: int = 8,
    search_fn: Optional[Callable[[str, int], list[dict[str, Any]]]] = None,
) -> list[SearchCandidate]:
    """Search for site_name + task_context in a single fast pass and rank by authenticity."""
    combined_query = f"{site_name.strip()} {task_context.strip()}".strip()

    raw_rows: list[dict[str, Any]] = []
    if search_fn is not None:
        raw_rows = await asyncio.to_thread(search_fn, combined_query, max_results)
    else:
        try:
            raw_rows = await _bing_html_search(combined_query, max_results)
        except Exception:
            raw_rows = []
        if not raw_rows:
            raw_rows = await asyncio.to_thread(_ddgs_search_sync, combined_query, max_results)

    seen_urls: set[str] = set()
    scored: list[SearchCandidate] = []
    for row in raw_rows:
        href = str(row.get("href") or row.get("url") or "").strip()
        if not href.startswith(("http://", "https://")):
            continue
        norm = href.rstrip("/")
        if norm in seen_urls:
            continue
        seen_urls.add(norm)
        cand = score_candidate(
            title=str(row.get("title") or ""),
            url=href,
            snippet=str(row.get("body") or row.get("snippet") or ""),
            intended_site=site_name,
            task_context=task_context,
        )
        scored.append(cand)

    scored.sort(key=lambda c: c.score, reverse=True)
    return scored[:max_results]


def format_candidates_report(site_name: str, candidates: list[SearchCandidate]) -> str:
    """Format ranked candidates clearly so the LLM verifies before opening."""
    if not candidates:
        return (
            f"No web search results found for '{site_name}'. "
            "Check your network connection or ask the user for the exact URL."
        )

    lines = [
        f"Verified search candidates for '{site_name}' (do NOT blindly pick non-official/wiki/ad links):"
    ]
    for idx, c in enumerate(candidates[:6], start=1):
        reason_str = ", ".join(c.notes) if c.notes else "general match"
        lines.append(
            f"{idx}. [{c.domain}] {c.title}\n"
            f"   URL: {c.url}\n"
            f"   Score: {c.score} ({reason_str}) | Snippet: {c.snippet}"
        )
    top = candidates[0]
    lines.append(
        f"\nRecommended official URL: {top.url} (domain: {top.base_domain}, score: {top.score}). "
        "Verify this matches the user's intended service before calling browser_open_url."
    )
    return "\n".join(lines)


async def fetch_webpage_text(url: str, max_chars: int = 1600) -> str:
    """Fetch and extract readable main text from an HTTP/HTTPS webpage."""
    if not url.startswith(("http://", "https://")):
        return ""
    try:
        client = _get_http_client()
        resp = await client.get(url)
        if resp.status_code != 200 or "text/html" not in (resp.headers.get("content-type") or "").lower():
            return ""
        soup = BeautifulSoup(resp.text, "lxml")
        for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header", "aside"]):
            tag.decompose()
        root = soup.find("main") or soup.find("article") or soup.body or soup
        chunks = [
            el.get_text(" ", strip=True)
            for el in root.find_all(["h1", "h2", "h3", "p", "li"], limit=60)
        ]
        joined = " ".join(c for c in chunks if len(c) >= 15)
        if not joined:
            joined = " ".join(root.get_text(" ", strip=True).split())
        return joined[:max_chars].strip()
    except Exception:
        return ""


async def fallback_web_search_and_extract(
    query: str,
    max_results: int = 5,
    max_pages: int = 2,
    search_fn: Optional[Callable[[str, int], list[dict[str, Any]]]] = None,
    fetch_fn: Optional[Callable[[str], Any]] = None,
) -> str:
    """Backup search + webpage text extraction when Google AI Mode is unavailable or insufficient."""
    candidates = await find_official_site_candidates(
        site_name=query,
        task_context="",
        max_results=max_results,
        search_fn=search_fn,
    )
    if not candidates:
        return f"Web search returned no results for '{query}'."

    top_urls = [c.url for c in candidates[:max_pages]]
    if fetch_fn is not None:
        extracted_texts = [str(await fetch_fn(u)) for u in top_urls]
    else:
        extracted_texts = list(await asyncio.gather(*(fetch_webpage_text(u) for u in top_urls)))

    lines = [f"Web search & extracted info for '{query}':"]
    for idx, cand in enumerate(candidates[:3], start=1):
        lines.append(f"{idx}. {cand.title} ({cand.url})")
        if cand.snippet:
            lines.append(f"   Snippet: {cand.snippet}")
    for url, body in zip(top_urls, extracted_texts):
        if body:
            lines.append(f"\nExtracted from {url}:\n{body[:600]}")
    return "\n".join(lines)
