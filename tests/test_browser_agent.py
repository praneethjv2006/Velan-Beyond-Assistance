"""Tests for official-website verification, Playwright interactive navigation, and safety gates."""

import asyncio
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from langchain_core.messages import HumanMessage

from velan.config import VelanSettings
from velan.memory.semantic_store import SemanticMemoryStore
from velan.memory.sqlite_store import SQLiteMemoryStore
from velan.tools.browser_agent import build_browser_tools
from velan.tools.registry import build_all_tools, select_tools_for_messages
from velan.tools.safety import PermissionLevel, evaluate_tool_call
from velan.tools.web_verifier import find_official_site_candidates

MOCK_BOOKING_HTML = """<!doctype html>
<html>
<head><title>BookMyShow Mock - Movies</title></head>
<body>
  <h1>Select City & Date</h1>
  <div id="status">City: None | Date: None</div>
  <div>
    <input id="city-input" type="text" placeholder="Search for your city" />
    <button onclick="setCity('Vijayawada')">Vijayawada</button>
    <button onclick="setCity('Hyderabad')">Hyderabad</button>
  </div>
  <div>
    <button onclick="setDate('18 Dec')">18 Dec</button>
    <button onclick="setDate('19 Dec')">19 Dec</button>
  </div>
  <div id="shows"></div>
  <button id="pay-btn" onclick="document.getElementById('shows').innerText='Paid'">Pay Now</button>
  <script>
    let city = 'None', date = 'None';
    function render() {
      document.getElementById('status').innerText = 'City: ' + city + ' | Date: ' + date;
      if (city === 'Vijayawada' && date === '19 Dec') {
        document.getElementById('shows').innerText = 'Showing Vijayawada movies for 19 Dec: Pushpa 2 at 7:00 PM';
      }
    }
    function setCity(c) { city = c; render(); }
    function setDate(d) { date = d; render(); }
  </script>
</body>
</html>
"""


def test_official_site_verification_avoids_blind_first_result() -> None:
    def _fake_search(query: str, max_results: int):
        return [
            {
                "title": "Book of Mysteries - Wikipedia",
                "href": "https://en.wikipedia.org/wiki/Book_of_Mysteries",
                "body": "Book of Mysteries is a novel...",
            },
            {
                "title": "BookMyShow Coupon Codes & Deals",
                "href": "https://coupondeals.example.com/bookmyshow-promo",
                "body": "Save 50% on movie tickets today",
            },
            {
                "title": "BookMyShow: Movie Tickets, Plays, Sports, Events & Cinemas",
                "href": "https://in.bookmyshow.com/",
                "body": "Book movie tickets online in Vijayawada and across India.",
            },
        ]

    candidates = asyncio.run(
        find_official_site_candidates(
            site_name="bookmyshoe",
            task_context="book movie ticket vijayawada 19th",
            search_fn=_fake_search,
        )
    )
    assert len(candidates) == 3
    assert candidates[0].base_domain == "bookmyshow.com"
    assert candidates[0].url == "https://in.bookmyshow.com/"


def test_playwright_navigation_filters_and_payment_safety(tmp_path: Path) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            body = MOCK_BOOKING_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    settings = VelanSettings(
        data_dir=tmp_path / "data",
        logs_dir=tmp_path / "logs",
        browser_headless=True,
    )
    tools, manager = build_browser_tools(settings)
    tmap = {t.name: t for t in tools}

    async def _run() -> None:
        try:
            snap1 = await tmap["browser_open_url"].ainvoke({"url": f"http://127.0.0.1:{port}/"})
            assert "BookMyShow Mock" in snap1
            assert "Vijayawada" in snap1
            assert "19 Dec" in snap1

            # Find element IDs dynamically from snapshot
            vijay_id = None
            date_id = None
            pay_id = None
            for line in snap1.splitlines():
                if '"Vijayawada"' in line:
                    vijay_id = int(line[1 : line.index("]")])
                elif '"19 Dec"' in line:
                    date_id = int(line[1 : line.index("]")])
                elif '"Pay Now"' in line:
                    pay_id = int(line[1 : line.index("]")])

            assert vijay_id is not None and date_id is not None and pay_id is not None

            # Verify clicking Pay Now is flagged DESTRUCTIVE by safety gate
            decision = evaluate_tool_call(
                "browser_interact",
                {"action": "click", "element_id": pay_id},
                settings,
                browser_element_label=manager.get_element_label(pay_id),
            )
            assert decision.level == PermissionLevel.DESTRUCTIVE
            assert decision.requires_confirmation is True

            # Apply city and date filters via Playwright
            snap2 = await tmap["browser_interact"].ainvoke({"action": "click", "element_id": vijay_id})
            assert "City: Vijayawada" in snap2

            snap3 = await tmap["browser_interact"].ainvoke({"action": "click", "element_id": date_id})
            assert "Showing Vijayawada movies for 19 Dec: Pushpa 2" in snap3
        finally:
            await manager.close()

    try:
        asyncio.run(_run())
    finally:
        server.shutdown()
        server.server_close()


def test_browser_safety_and_tool_scoping(tmp_path: Path) -> None:
    settings = VelanSettings(data_dir=tmp_path / "data", logs_dir=tmp_path / "logs")
    blocked = evaluate_tool_call("browser_open_url", {"url": "file:///C:/Windows/win.ini"}, settings)
    assert blocked.level == PermissionLevel.BLOCKED

    all_tools = build_all_tools(
        settings,
        SQLiteMemoryStore(tmp_path / "m.db"),
        SemanticMemoryStore(tmp_path / "c", enabled=False),
    )
    scoped = select_tools_for_messages(
        [HumanMessage(content="Book a movie ticket in Vijayawada on 19th using bookmyshoe")],
        all_tools,
    )
    names = {t.name for t in scoped}
    assert {
        "google_ai_search",
        "google_ai_followup",
        "web_find_official_site",
        "browser_open_url",
        "browser_inspect_page",
        "browser_interact",
    } <= names

    # Online factual/current queries bind google_ai_search + backup browser tools
    online_scoped = select_tools_for_messages(
        [HumanMessage(content="What is the latest weather in Hyderabad today?")],
        all_tools,
    )
    online_names = {t.name for t in online_scoped}
    assert {"google_ai_search", "google_ai_followup", "web_find_official_site"} <= online_names

    # Pure offline conceptual queries still bind 0 tools
    assert select_tools_for_messages([HumanMessage(content="Explain what RAM is")], all_tools) == []

    # Safety tier for AI Mode tools is SAFE
    assert evaluate_tool_call("google_ai_search", {"query": "weather"}, settings).level == PermissionLevel.SAFE
    assert (
        evaluate_tool_call("google_ai_followup", {"followup_query": "tomorrow?"}, settings).level
        == PermissionLevel.SAFE
    )


def test_google_ai_mode_followup_and_web_fallback(tmp_path: Path, monkeypatch) -> None:
    from velan.tools import browser_agent
    from velan.tools.web_verifier import fallback_web_search_and_extract

    MOCK_AI_MODE_HTML = """<!doctype html>
<html>
<head><title>Google AI Mode Mock</title></head>
<body>
  <main>
    <div id="ai-thread">
      <p>Google AI Mode summary: Hyderabad today is 31 degrees Celsius and sunny with light winds.</p>
      <a href="https://weather.example.com/hyderabad">Weather Example</a>
    </div>
    <textarea id="ai-followup" placeholder="Ask anything or follow up"></textarea>
  </main>
  <script>
    const box = document.getElementById('ai-followup');
    box.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        const p = document.createElement('p');
        p.innerText = 'Follow-up answer: Tomorrow in Hyderabad will be 29 degrees Celsius with evening clouds.';
        document.getElementById('ai-thread').appendChild(p);
        box.value = '';
      }
    });
  </script>
</body>
</html>
"""

    class AiHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            body = MOCK_AI_MODE_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), AiHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    settings = VelanSettings(
        data_dir=tmp_path / "data",
        logs_dir=tmp_path / "logs",
        browser_headless=True,
    )
    tools, manager = build_browser_tools(settings)
    tmap = {t.name: t for t in tools}

    async def _run() -> None:
        try:
            # 1) Test AI Mode response extraction + follow-up in Playwright using our local mock AI Mode page
            page = await manager._ensure_page()
            await page.goto(f"http://127.0.0.1:{port}/?udm=50&q=weather+hyderabad")
            data1, err1 = await manager._wait_for_ai_mode_response(page, previous_text="", timeout_s=4.0)
            assert err1 is None and data1 is not None
            manager._ai_mode_active = True
            manager._last_ai_mode_text = str(data1.get("text", ""))
            res1 = manager._format_ai_mode_result("weather hyderabad", data1, is_followup=False)
            assert "31 degrees Celsius" in res1
            assert "weather.example.com" in res1
            assert "google_ai_followup" in res1

            # Ask follow-up via google_ai_followup tool
            res2 = await tmap["google_ai_followup"].ainvoke({"followup_query": "what about tomorrow"})
            assert "29 degrees Celsius" in res2
            assert "Follow-up answer" in res2

            # 2) Test automatic fallback when Google AI Mode is blocked/unavailable
            async def _fake_fallback(q: str) -> str:
                return f"Fallback extracted website info for '{q}': Pushpa 2 showtimes 7 PM."

            monkeypatch.setattr(browser_agent, "fallback_web_search_and_extract", _fake_fallback)

            async def _fake_goto_blocked(*args, **kwargs):
                await page.set_content("<html><body>Verify you are human - unusual traffic</body></html>")

            monkeypatch.setattr(page, "goto", _fake_goto_blocked)
            res_fb = await tmap["google_ai_search"].ainvoke({"query": "pushpa 2 showtimes"})
            assert "Using backup website search & extraction" in res_fb
            assert "Pushpa 2 showtimes 7 PM" in res_fb

            # 3) Test fallback_web_search_and_extract directly with fake search + fetch
            async def _fake_fetch(url: str) -> str:
                return f"Extracted article body from {url}: Python 3.13 adds free-threaded mode."

            direct_fb = await fallback_web_search_and_extract(
                "Python 3.13 features",
                search_fn=lambda q, n: [
                    {
                        "title": "Python 3.13 Release",
                        "href": "https://docs.python.org/3.13/whatsnew/3.13.html",
                        "body": "Overview of Python 3.13 changes.",
                    }
                ],
                fetch_fn=_fake_fetch,
            )
            assert "Python 3.13 adds free-threaded mode" in direct_fb
            assert "docs.python.org" in direct_fb
        finally:
            await manager.close()

    try:
        asyncio.run(_run())
    finally:
        server.shutdown()
        server.server_close()


def test_official_site_sqlite_cache_persists_across_restarts(tmp_path: Path, monkeypatch) -> None:
    from velan.memory.sqlite_store import SQLiteMemoryStore
    from velan.tools import browser_agent
    from velan.tools.web_verifier import SearchCandidate

    calls = 0

    async def _fake_find(site_name: str, task_context: str = ""):
        nonlocal calls
        calls += 1
        return [
            SearchCandidate(
                title="GitHub · Build and ship software",
                url="https://github.com/",
                domain="github.com",
                base_domain="github.com",
                snippet="GitHub is where people build software.",
                score=9.5,
                notes=["Exact brand match"],
            )
        ]

    monkeypatch.setattr(browser_agent, "find_official_site_candidates", _fake_find)

    settings = VelanSettings(
        data_dir=tmp_path / "data",
        logs_dir=tmp_path / "logs",
        browser_headless=True,
    )
    db_path = tmp_path / "mem.db"

    async def _run() -> None:
        sqlite1 = SQLiteMemoryStore(db_path)
        await sqlite1.initialize()
        tools1, mgr1 = build_browser_tools(settings, sqlite_store=sqlite1)
        t1 = {t.name: t for t in tools1}
        try:
            res1 = await t1["web_find_official_site"].ainvoke(
                {"site_name": "github", "task_context": "repos"}
            )
            assert "https://github.com/" in res1
            assert calls == 1
        finally:
            await mgr1.close()
            await sqlite1.close()

        sqlite2 = SQLiteMemoryStore(db_path)
        await sqlite2.initialize()
        tools2, mgr2 = build_browser_tools(settings, sqlite_store=sqlite2)
        t2 = {t.name: t for t in tools2}
        try:
            res2 = await t2["web_find_official_site"].ainvoke(
                {"site_name": "GitHub", "task_context": "Repos"}
            )
            assert "https://github.com/" in res2
            assert calls == 1
        finally:
            await mgr2.close()
            await sqlite2.close()

    asyncio.run(_run())
