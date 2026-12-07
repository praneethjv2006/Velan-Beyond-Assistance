"""Playwright-powered interactive browser tools using local Chrome/Edge."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Literal, Optional

from langchain_core.tools import BaseTool, tool
from playwright.async_api import Browser, BrowserContext, Page, Playwright, async_playwright

from velan.agent.execution import checkpoint_if_active
from velan.config import VelanSettings
from velan.tools.safety import validate_http_url
from velan.tools.web_verifier import find_official_site_candidates, format_candidates_report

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
            out.append(f"Visible text: {snippet[:350]}")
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
            page = await self._ensure_page()
            await checkpoint_if_active()
            await page.goto(safe_url, wait_until="domcontentloaded", timeout=self.settings.browser_timeout_ms)
            await checkpoint_if_active()
            return await self._snapshot_page(page)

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
) -> tuple[list[BaseTool], BrowserSessionManager]:
    """Create official-site verification and interactive Playwright browser tools."""
    manager = BrowserSessionManager(settings)

    @tool
    async def web_find_official_site(site_name: str, task_context: str = "") -> str:
        """Search and verify the official website URL for a brand or service (fixes typos, avoids ads/wikis/wrong sites). Always call this before browser_open_url when the user gives a site name."""
        candidates = await find_official_site_candidates(site_name, task_context=task_context)
        return format_candidates_report(site_name, candidates)

    @tool
    async def browser_open_url(url: str) -> str:
        """Open a verified http/https URL in the interactive Chrome window and return numbered visible elements."""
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
        web_find_official_site,
        browser_open_url,
        browser_inspect_page,
        browser_interact,
    ]
    return tools, manager
