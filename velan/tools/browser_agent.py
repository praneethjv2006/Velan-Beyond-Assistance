"""Playwright-powered interactive browser tools using local Chrome/Edge."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Literal, Optional
from urllib.parse import quote_plus

from langchain_core.tools import BaseTool, tool
from playwright.async_api import Browser, BrowserContext, Page, Playwright, async_playwright

from velan.agent.execution import checkpoint_if_active
from velan.config import VelanSettings
from velan.tools.safety import validate_http_url
from velan.tools.web_verifier import (
    SearchCandidate,
    fallback_web_search_and_extract,
    find_official_site_candidates,
    format_candidates_report,
)

if TYPE_CHECKING:
    from velan.memory.sqlite_store import SQLiteMemoryStore

logger = logging.getLogger(__name__)

# JavaScript injected into the active page to label visible interactive elements
# and return a compact, token-efficient summary for Qwen 3.5 4B.
_EXTRACT_DOM_JS = """
(maxElements) => {
  const _isVisibleFast = (el) => {
    if (el.offsetParent === null) {
      const s = window.getComputedStyle(el);
      if (!s || (s.position !== 'fixed' && s.position !== 'sticky')) return false;
    }
    const rect = el.getBoundingClientRect();
    if (rect.width <= 4 || rect.height <= 4 || rect.bottom < 0 || rect.top > (window.innerHeight + 350)) {
      return false;
    }
    const style = window.getComputedStyle(el);
    return Boolean(style && style.visibility !== 'hidden' && style.display !== 'none' && style.opacity !== '0');
  };

  // Clear stale tags
  document.querySelectorAll('[data-velan-id]').forEach(e => e.removeAttribute('data-velan-id'));

  const selector = [
    'a[href]',
    'button',
    'input:not([type="hidden"])',
    'select',
    'textarea',
    '[role="button"]',
    '[role="link"]',
    '[role="tab"]',
    '[role="option"]',
    '[role="menuitem"]',
    '[role="textbox"]',
    '[role="combobox"]',
    '[role="checkbox"]',
    '[role="radio"]'
  ].join(',');

  const raw = Array.from(document.querySelectorAll(selector));
  const elements = [];
  let idx = 1;

  for (const el of raw) {
    if (elements.length >= maxElements) break;
    if (!_isVisibleFast(el)) continue;
    if (el.disabled || el.getAttribute('aria-disabled') === 'true') continue;

    const tag = el.tagName.toLowerCase();
    const role = el.getAttribute('role') || '';
    const type = el.getAttribute('type') || '';
    const placeholder = el.getAttribute('placeholder') || '';
    const aria = el.getAttribute('aria-label') || '';
    const titleAttr = el.getAttribute('title') || '';
    const val = (tag === 'input' || tag === 'textarea' || tag === 'select') ? (el.value || '') : '';
    const text = (el.innerText || el.textContent || '').replace(/\\s+/g, ' ').trim();

    const label = (aria || placeholder || text || titleAttr || val).slice(0, 70);
    if (!label && tag !== 'input' && tag !== 'select' && tag !== 'textarea') continue;

    el.setAttribute('data-velan-id', String(idx));
    let desc = `[${idx}] ${tag}`;
    if (type) desc += `[${type}]`;
    else if (role) desc += `[${role}]`;
    if (label) desc += `: "${label}"`;
    if (val && val !== label) desc += ` (value="${val.slice(0, 30)}")`;
    if (tag === 'select') {
      const opts = Array.from(el.options).slice(0, 6).map(o => o.text.trim()).filter(Boolean);
      if (opts.length) desc += ` options=[${opts.join(', ')}]`;
    }
    elements.push(desc);
    idx += 1;
  }

  const headings = Array.from(document.querySelectorAll('h1, h2, h3'))
    .filter(_isVisibleFast)
    .map(h => (h.innerText || '').replace(/\\s+/g, ' ').trim())
    .filter(Boolean)
    .slice(0, 6);

  const bodyText = (document.body ? document.body.innerText : '')
    .replace(/\\s+/g, ' ')
    .trim()
    .slice(0, 600);

  return {
    title: document.title || '',
    url: window.location.href,
    headings,
    bodySnippet: bodyText,
    elements
  };
}
"""

_ANTI_BOT_MARKERS = (
    "verify you are human",
    "checking your browser",
    "just a moment...",
    "cf-turnstile",
    "g-recaptcha",
    "hcaptcha",
    "access denied",
    "unusual traffic",
)

_AI_UNAVAILABLE_MARKERS = (
    "sign in to access ai mode",
    "ai mode isn't available",
    "ai mode is not available",
    "turn on ai mode",
)

_PROBE_AI_MODE_JS = """
(prevTail) => {
  const url = (window.location.href || '').toLowerCase();
  const title = (document.title || '').toLowerCase();
  const root = document.querySelector('main, [role="main"], #rcnt, #center_col') || document.body;
  const raw = root ? (root.innerText || root.textContent || '') : '';
  const trimmed = raw.trim();
  const low = (url + ' ' + title + ' ' + trimmed.slice(0, 1200)).toLowerCase();

  let blockedReason = '';
  if (url.includes('/sorry/') || /verify you are human|checking your browser|cf-turnstile|g-recaptcha|hcaptcha|access denied|unusual traffic/.test(low)) {
    blockedReason = 'blocked by anti-bot/CAPTCHA check';
  } else if (/sign in to access ai mode|ai mode isn't available|ai mode is not available|turn on ai mode/.test(low)) {
    blockedReason = 'Google AI Mode requires sign-in or is unavailable';
  }

  let hasFollowupInput = false;
  const inputs = document.querySelectorAll('textarea, [role="textbox"], [contenteditable="true"], input[type="text"]');
  for (const el of inputs) {
    const rect = el.getBoundingClientRect();
    if (rect.width < 80 || rect.height < 18) continue;
    const ph = ((el.getAttribute('placeholder') || '') + ' ' + (el.getAttribute('aria-label') || '')).toLowerCase();
    if (ph.includes('ask') || ph.includes('follow') || ph.includes('anything') || ph.includes('question') || rect.top > window.innerHeight * 0.35) {
      hasFollowupInput = true;
      break;
    }
  }

  if (!blockedReason && url.includes('google.com') && !url.includes('udm=50') && !hasFollowupInput && trimmed.length > 80) {
    blockedReason = 'redirected away from Google AI Mode';
  }

  const busy = Boolean(document.querySelector('[aria-busy="true"], [role="progressbar"]')) ||
    /\\b(thinking|generating|searching)\\.{0,3}$/i.test(trimmed.slice(-40));
  const tail = trimmed.slice(-120);
  return {
    blockedReason,
    busy,
    hasFollowupInput,
    textLen: trimmed.length,
    tail,
    changedFromPrev: tail !== prevTail
  };
}
"""

_EXTRACT_AI_MODE_JS = """
() => {
  const url = window.location.href || '';
  const title = document.title || '';
  const root = document.querySelector('main, [role="main"], #rcnt, #center_col') || document.body;
  let rawText = (root ? (root.innerText || root.textContent || '') : '')
    .replace(/\\r/g, '')
    .replace(/[ \\t]+/g, ' ')
    .replace(/\\n{3,}/g, '\\n\\n')
    .trim();

  // Strip common leading Google SERP navigation labels to keep LLM prefill tokens minimal
  const navJunk = new Set([
    'skip to main content', 'accessibility help', 'accessibility feedback',
    'filters and topics', 'ai mode', 'all', 'images', 'videos', 'news',
    'shopping', 'maps', 'more', 'tools', 'search results', 'sign in'
  ]);
  const lines = rawText.split('\\n');
  let startIdx = 0;
  while (startIdx < lines.length && navJunk.has(lines[startIdx].trim().toLowerCase())) {
    startIdx += 1;
  }
  rawText = lines.slice(startIdx).join('\\n').trim();

  // Locate and tag the AI Mode follow-up input box if visible
  document.querySelectorAll('[data-velan-ai-input]').forEach(el => el.removeAttribute('data-velan-ai-input'));
  const inputs = Array.from(document.querySelectorAll('textarea, [role="textbox"], [contenteditable="true"], input[type="text"]'));
  let hasFollowupInput = false;
  let bestInput = null;
  let bestScore = -1;

  for (const el of inputs) {
    const rect = el.getBoundingClientRect();
    if (rect.width < 80 || rect.height < 18) continue;
    const style = window.getComputedStyle(el);
    if (!style || style.display === 'none' || style.visibility === 'hidden') continue;
    const ph = ((el.getAttribute('placeholder') || '') + ' ' + (el.getAttribute('aria-label') || '')).toLowerCase();
    let score = 0;
    if (ph.includes('ask') || ph.includes('follow') || ph.includes('anything') || ph.includes('question')) score += 10;
    if (rect.top > window.innerHeight * 0.35) score += 3;
    if (el.tagName.toLowerCase() === 'textarea' || el.getAttribute('role') === 'textbox') score += 2;
    if (score > bestScore) {
      bestScore = score;
      bestInput = el;
    }
  }
  if (bestInput && bestScore >= 3) {
    bestInput.setAttribute('data-velan-ai-input', '1');
    hasFollowupInput = true;
  }

  // Collect up to 2 external cited links
  const links = [];
  const seen = new Set();
  if (root) {
    for (const a of Array.from(root.querySelectorAll('a[href]'))) {
      const href = a.href || '';
      if (!href.startsWith('http')) continue;
      try {
        const host = new URL(href).hostname.toLowerCase();
        if (host.endsWith('google.com') || host.endsWith('gstatic.com')) continue;
        if (seen.has(href)) continue;
        seen.add(href);
        const label = (a.innerText || a.getAttribute('aria-label') || host).replace(/\\s+/g, ' ').trim().slice(0, 60);
        links.push({ title: label || host, url: href });
        if (links.length >= 2) break;
      } catch (e) {}
    }
  }

  return {
    url,
    title,
    text: rawText.slice(0, 2400),
    hasFollowupInput,
    links
  };
}
"""


class BrowserSessionManager:
    """Manages a persistent Playwright Chrome/Edge session for multi-step web tasks."""

    def __init__(self, settings: VelanSettings) -> None:
        self.settings = settings
        self._pw: Optional[Playwright] = None
        self._browser: Optional[Browser] = None
        self._context: Optional[BrowserContext] = None
        self._page: Optional[Page] = None
        self._lock = asyncio.Lock()
        self._element_labels: dict[int, str] = {}
        self._ai_mode_active: bool = False
        self._last_ai_mode_text: str = ""

    async def _ensure_page(self) -> Page:
        if self._page is not None and not self._page.is_closed():
            return self._page

        if self._pw is None:
            self._pw = await async_playwright().start()

        if self._browser is None or not self._browser.is_connected():
            last_err: Exception | None = None
            for channel in ("chrome", "msedge", None):
                try:
                    kwargs: dict[str, Any] = {
                        "headless": self.settings.browser_headless,
                        "args": [
                            "--disable-blink-features=AutomationControlled",
                            "--no-first-run",
                            "--no-default-browser-check",
                            "--disable-extensions",
                            "--disable-background-networking",
                        ],
                    }
                    if channel is not None:
                        kwargs["channel"] = channel
                    self._browser = await self._pw.chromium.launch(**kwargs)
                    break
                except Exception as exc:
                    last_err = exc
            if self._browser is None:
                raise RuntimeError(f"Failed to launch Chrome/Edge browser: {last_err}")

        if self._context is None:
            self._context = await self._browser.new_context(
                viewport={"width": 1280, "height": 820},
                locale="en-IN",
            )
        self._page = await self._context.new_page()
        self._page.set_default_timeout(self.settings.browser_timeout_ms)
        return self._page

    async def close(self) -> str:
        """Close the Playwright browser session cleanly."""
        async with self._lock:
            self._element_labels.clear()
            self._ai_mode_active = False
            self._last_ai_mode_text = ""
            if self._context is not None:
                try:
                    await self._context.close()
                except Exception:
                    pass
                self._context = None
            if self._browser is not None:
                try:
                    await self._browser.close()
                except Exception:
                    pass
                self._browser = None
            if self._pw is not None:
                try:
                    await self._pw.stop()
                except Exception:
                    pass
                self._pw = None
            self._page = None
        return "Closed browser session."

    def get_element_label(self, element_id: int) -> str:
        return self._element_labels.get(element_id, "")

    async def _snapshot_page(self, page: Page, settle_s: float = 0.05) -> str:
        try:
            await page.wait_for_load_state("domcontentloaded", timeout=5000)
        except Exception:
            pass
        if settle_s > 0:
            await asyncio.sleep(settle_s)

        data = await page.evaluate(_EXTRACT_DOM_JS, self.settings.browser_max_elements)
        title = data.get("title", "")
        url = data.get("url", "")
        headings = data.get("headings") or []
        snippet = data.get("bodySnippet", "")
        elements = data.get("elements") or []

        # Cache element ID -> text label for safety checks (e.g. payment/checkout detection)
        self._element_labels.clear()
        for line in elements:
            if line.startswith("[") and "]" in line:
                try:
                    eid = int(line[1 : line.index("]")])
                    self._element_labels[eid] = line
                except ValueError:
                    pass

        lower_check = f"{title} {snippet}".lower()
        if any(marker in lower_check for marker in _ANTI_BOT_MARKERS):
            return (
                f"Page: {title} ({url})\n"
                "BLOCKED_OR_CHALLENGE: This site is showing an anti-bot/CAPTCHA or access check. "
                "Ask the user to complete verification directly in the visible browser window, "
                "then call browser_inspect_page."
            )

        out = [f"Page: {title}", f"URL: {url}"]
        if headings:
            out.append("Headings: " + " | ".join(headings))
        if snippet:
            out.append(f"Visible text: {snippet[:700]}")
        out.append("Interactive elements:")
        if elements:
            out.extend(elements)
        else:
            out.append("(none visible; try scrolling or waiting)")
        return "\n".join(out)

    async def open_url(self, url: str) -> str:
        safe_url = validate_http_url(url)
        async with self._lock:
            await checkpoint_if_active()
            self._ai_mode_active = False
            page = await self._ensure_page()
            await checkpoint_if_active()
            await page.goto(safe_url, wait_until="domcontentloaded", timeout=self.settings.browser_timeout_ms)
            await checkpoint_if_active()
            return await self._snapshot_page(page)

    @staticmethod
    def _is_ai_mode_blocked_or_unavailable(data: dict[str, Any]) -> Optional[str]:
        url = str(data.get("url", "")).lower()
        title = str(data.get("title", "")).lower()
        text = str(data.get("text", "")).lower()
        combined = f"{url} {title} {text}"
        if "/sorry/" in url or any(m in combined for m in _ANTI_BOT_MARKERS):
            return "blocked by anti-bot/CAPTCHA check"
        if any(m in combined for m in _AI_UNAVAILABLE_MARKERS):
            return "Google AI Mode requires sign-in or is unavailable"
        if "udm=50" not in url and "google.com" in url and not data.get("hasFollowupInput"):
            return "redirected away from Google AI Mode"
        return None

    async def _wait_for_ai_mode_response(
        self,
        page: Page,
        previous_text: str = "",
        timeout_s: float = 6.0,
    ) -> tuple[Optional[dict[str, Any]], Optional[str]]:
        """Fast lightweight probe loop (150ms) until Google AI Mode stabilizes or blocks."""
        deadline = asyncio.get_running_loop().time() + timeout_s
        prev_tail = previous_text.strip()[-120:] if previous_text else ""
        prev_len = len(previous_text.strip())
        last_len = -1
        last_tail = ""
        stable_count = 0

        while asyncio.get_running_loop().time() < deadline:
            await checkpoint_if_active()
            probe = await page.evaluate(_PROBE_AI_MODE_JS, prev_tail)
            blocked_reason = str(probe.get("blockedReason") or "")
            if blocked_reason:
                return None, blocked_reason

            cur_len = int(probe.get("textLen") or 0)
            cur_tail = str(probe.get("tail") or "")
            busy = bool(probe.get("busy"))
            has_followup = bool(probe.get("hasFollowupInput"))
            is_new = cur_len >= 60 and (
                not previous_text or cur_len > prev_len + 20 or bool(probe.get("changedFromPrev"))
            )

            if is_new:
                if cur_len == last_len and cur_tail == last_tail and not busy:
                    stable_count += 1
                    required_stable = 1 if has_followup else 2
                    if stable_count >= required_stable:
                        data = await page.evaluate(_EXTRACT_AI_MODE_JS)
                        err = self._is_ai_mode_blocked_or_unavailable(data)
                        return (None, err) if err else (data, None)
                else:
                    stable_count = 0
                    last_len = cur_len
                    last_tail = cur_tail
            await asyncio.sleep(0.15)

        data = await page.evaluate(_EXTRACT_AI_MODE_JS)
        err = self._is_ai_mode_blocked_or_unavailable(data)
        if err is not None:
            return None, err
        cur_text = str(data.get("text", "")).strip()
        if cur_text and cur_text != previous_text and len(cur_text) >= 60:
            return data, None
        return data, "Google AI Mode timed out before producing an answer"

    @staticmethod
    def _format_ai_mode_result(
        query: str,
        data: dict[str, Any],
        previous_text: str = "",
        is_followup: bool = False,
    ) -> str:
        full_text = str(data.get("text", "")).strip()
        answer = full_text
        if is_followup and previous_text and full_text.startswith(previous_text[:160]):
            delta = full_text[len(previous_text) :].strip()
            if len(delta) >= 25:
                answer = delta
        # Keep output concise (~950 chars) so Qwen 3.5 4B CPU prefill finishes quickly
        answer = answer[:950].strip()

        links = data.get("links") or []
        sources_lines = [
            f"- {item.get('title', 'Source')}: {item.get('url', '')}"
            for item in links[:2]
            if item.get("url")
        ]
        header = (
            f"Google AI Mode follow-up ({query}):"
            if is_followup
            else f"Google AI Mode ({query}):"
        )
        parts = [header, answer]
        if sources_lines:
            parts.append("Sources:\n" + "\n".join(sources_lines))
        if data.get("hasFollowupInput"):
            parts.append("Follow-up available via google_ai_followup if needed; otherwise answer concisely.")
        return "\n".join(parts)

    async def google_ai_search(self, query: str) -> str:
        """Search using Google AI Mode (udm=50) with speculative parallel web backup."""
        cleaned = query.strip()
        if not cleaned:
            return "Search query cannot be empty."
        ai_url = f"https://www.google.com/search?udm=50&q={quote_plus(cleaned)}"

        # Launch backup search in parallel so fallback adds 0ms if AI Mode blocks/times out
        fallback_task = asyncio.create_task(fallback_web_search_and_extract(cleaned))
        err: Optional[str] = None
        try:
            async with self._lock:
                await checkpoint_if_active()
                page = await self._ensure_page()
                await checkpoint_if_active()
                await page.goto(ai_url, wait_until="domcontentloaded", timeout=min(self.settings.browser_timeout_ms, 8000))
                data, err = await self._wait_for_ai_mode_response(page, previous_text="", timeout_s=6.0)
                if err is None and data is not None:
                    self._ai_mode_active = True
                    self._last_ai_mode_text = str(data.get("text", "")).strip()
                    return self._format_ai_mode_result(cleaned, data, is_followup=False)
                self._ai_mode_active = False
        except Exception as exc:
            err = str(exc)
            self._ai_mode_active = False
        finally:
            if err is None and not fallback_task.done():
                fallback_task.cancel()
                try:
                    await fallback_task
                except BaseException:
                    pass

        fallback = await fallback_task
        return f"Google AI Mode unavailable ({err}). Using backup website search & extraction:\n{fallback}"

    async def google_ai_followup(self, followup_query: str) -> str:
        """Ask a follow-up question in the active Google AI Mode conversation, with parallel web backup."""
        cleaned = followup_query.strip()
        if not cleaned:
            return "Follow-up question cannot be empty."

        if self._page is None or self._page.is_closed() or not self._ai_mode_active:
            return await self.google_ai_search(cleaned)

        fallback_task = asyncio.create_task(fallback_web_search_and_extract(cleaned))
        err: Optional[str] = None
        try:
            async with self._lock:
                await checkpoint_if_active()
                page = self._page
                data_before = await page.evaluate(_EXTRACT_AI_MODE_JS)
                if not data_before.get("hasFollowupInput"):
                    err = "follow-up input box not found in Google AI Mode"
                else:
                    prev_text = str(data_before.get("text", "")).strip() or self._last_ai_mode_text
                    locator = page.locator('[data-velan-ai-input="1"]').first
                    await locator.scroll_into_view_if_needed()
                    await locator.click()
                    try:
                        await locator.fill(cleaned)
                    except Exception:
                        await page.keyboard.type(cleaned)
                    await locator.press("Enter")
                    data_after, wait_err = await self._wait_for_ai_mode_response(
                        page, previous_text=prev_text, timeout_s=6.0
                    )
                    if wait_err is None and data_after is not None:
                        self._last_ai_mode_text = str(data_after.get("text", "")).strip()
                        return self._format_ai_mode_result(
                            cleaned, data_after, previous_text=prev_text, is_followup=True
                        )
                    err = wait_err
        except Exception as exc:
            err = str(exc)
        finally:
            if err is None and not fallback_task.done():
                fallback_task.cancel()
                try:
                    await fallback_task
                except BaseException:
                    pass

        fallback = await fallback_task
        return f"Google AI Mode follow-up failed ({err}). Using backup website search & extraction:\n{fallback}"

    async def inspect_page(self) -> str:
        async with self._lock:
            await checkpoint_if_active()
            if self._page is None or self._page.is_closed():
                return "No browser page is currently open. Call browser_open_url first."
            return await self._snapshot_page(self._page, settle_s=0.0)

    async def interact(
        self,
        action: str,
        element_id: Optional[int] = None,
        text: str = "",
        press_enter: bool = False,
    ) -> str:
        act = action.lower().strip()
        if act == "close":
            return await self.close()

        async with self._lock:
            await checkpoint_if_active()
            if self._page is None or self._page.is_closed():
                return "No browser page is currently open. Call browser_open_url first."
            page = self._page

            if act == "scroll_down":
                await page.mouse.wheel(0, 600)
                return await self._snapshot_page(page)
            if act == "scroll_up":
                await page.mouse.wheel(0, -600)
                return await self._snapshot_page(page)
            if act == "back":
                await page.go_back(wait_until="domcontentloaded")
                return await self._snapshot_page(page)
            if act == "press_key":
                await page.keyboard.press(text.strip() or "Enter")
                return await self._snapshot_page(page)

            if element_id is None:
                return f"element_id is required for action '{action}'."

            locator = page.locator(f'[data-velan-id="{element_id}"]').first
            if await locator.count() == 0:
                return (
                    f"Element [{element_id}] was not found on the current page. "
                    "Call browser_inspect_page to get fresh element IDs."
                )

            if act == "click":
                await locator.scroll_into_view_if_needed()
                await locator.click()
            elif act == "type":
                await locator.scroll_into_view_if_needed()
                await locator.click()
                await locator.fill(text)
                if press_enter:
                    await locator.press("Enter")
            elif act == "select_option":
                await locator.scroll_into_view_if_needed()
                try:
                    await locator.select_option(label=text)
                except Exception:
                    await locator.select_option(value=text)
            else:
                return f"Unsupported browser action '{action}'."

            # Handle if click opened a new tab in the same browser context
            if self._context is not None and len(self._context.pages) > 1:
                newest = self._context.pages[-1]
                if not newest.is_closed():
                    self._page = newest
                    page = newest

            await checkpoint_if_active()
            return await self._snapshot_page(page)


def build_browser_tools(
    settings: VelanSettings,
    sqlite_store: Optional["SQLiteMemoryStore"] = None,
) -> tuple[list[BaseTool], BrowserSessionManager]:
    """Create official-site verification and interactive Playwright browser tools."""
    manager = BrowserSessionManager(settings)

    @tool
    async def google_ai_search(query: str) -> str:
        """Search online using Google AI Mode (udm=50) and extract the synthesized answer. Automatically falls back to website search and text extraction if AI Mode is unavailable."""
        return await manager.google_ai_search(query)

    @tool
    async def google_ai_followup(followup_query: str) -> str:
        """Ask a follow-up question in the active Google AI Mode session when the initial answer is insufficient. Falls back to website search if needed."""
        return await manager.google_ai_followup(followup_query)

    @tool
    async def web_find_official_site(site_name: str, task_context: str = "") -> str:
        """Backup search tool: find and verify official website URLs for a brand, service, or topic when Google AI Mode is insufficient."""
        if sqlite_store is not None:
            cached = await sqlite_store.get_cached_official_site(
                site_name, task_context=task_context
            )
            if cached is not None:
                candidate = SearchCandidate(
                    title=cached["title"],
                    url=cached["url"],
                    domain=cached["domain"],
                    base_domain=cached["base_domain"],
                    snippet=cached["snippet"],
                    score=float(cached["score"]),
                    notes=list(cached.get("notes", [])),
                )
                return format_candidates_report(site_name, [candidate])

        candidates = await find_official_site_candidates(site_name, task_context=task_context)
        if sqlite_store is not None and candidates and candidates[0].score >= 3.0:
            top = candidates[0]
            await sqlite_store.upsert_cached_official_site(
                site_name,
                task_context,
                title=top.title,
                url=top.url,
                domain=top.domain,
                base_domain=top.base_domain,
                snippet=top.snippet,
                score=top.score,
                notes=top.notes,
            )
        return format_candidates_report(site_name, candidates)

    @tool
    async def browser_open_url(url: str) -> str:
        """Open a verified http/https URL in the interactive Chrome window and return numbered visible elements and page text."""
        return await manager.open_url(url)

    @tool
    async def browser_inspect_page() -> str:
        """Inspect the current open webpage and return numbered visible elements, headings, and text."""
        return await manager.inspect_page()

    @tool
    async def browser_interact(
        action: Literal[
            "click",
            "type",
            "select_option",
            "press_key",
            "scroll_down",
            "scroll_up",
            "back",
            "close",
        ],
        element_id: Optional[int] = None,
        text: str = "",
        press_enter: bool = False,
    ) -> str:
        """Interact with the open webpage by element_id (from the latest snapshot) and return updated page elements."""
        return await manager.interact(
            action=action,
            element_id=element_id,
            text=text,
            press_enter=press_enter,
        )

    tools = [
        google_ai_search,
        google_ai_followup,
        web_find_official_site,
        browser_open_url,
        browser_inspect_page,
        browser_interact,
    ]
    return tools, manager
