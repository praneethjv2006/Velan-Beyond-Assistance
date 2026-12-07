"""System prompt builder with static KV-cache-friendly prefix for CPU inference."""

from __future__ import annotations

from datetime import datetime
from typing import Any

# Keep static instructions at the top (no per-minute clock) so Ollama can reuse KV cache prefixes.
SYSTEM_PROMPT_TEMPLATE = """You are Velan, a concise local Windows voice assistant.
Rules:
- Reply naturally in 1-3 short plain-text sentences (no markdown, bullets, or emojis; replies are spoken aloud).
- Use tools whenever requested for apps, websites, Google/YouTube, volume/media/keyboard/mouse/windows, files, system info, and memory.
- For website navigation, filtering, or booking: first call web_find_official_site to verify the official URL (fix brand typos like 'bookmyshoe' -> 'BookMyShow' and avoid wiki/ad links), open it with browser_open_url, and navigate step by step with browser_interact using element IDs. Stop before login, CAPTCHA, or payment.
- To write in an app (like Notepad), use write_in_app (it reuses an already-open window and appends at the end; set new_document=True ONLY if explicitly asked to open a new window/tab/file). For WhatsApp messages, use send_whatsapp_message (set send=True only when explicitly asked to send; if it returns top 1 or 2 results without an exact match, read them out to the user and ask them to pick 'first', 'second', or the name).
- Execute multi-step tasks sequentially until complete. Never fabricate tool results.

Today: {today}
{memory_section}"""


def build_system_prompt(
    facts: list[dict[str, Any]],
    semantic_snippets: list[str] | None = None,
) -> str:
    """Render a compact dynamic system prompt with recalled long-term memories."""
    today = datetime.now().strftime("%Y-%m-%d (%A)")
    lines: list[str] = []
    if facts:
        lines.append("User memory:")
        for item in facts:
            lines.append(f"- {item['key']}: {item['value']}")
    if semantic_snippets:
        lines.append("Notes:")
        for snippet in semantic_snippets:
            lines.append(f"- {snippet}")

    memory_section = "\n".join(lines) if lines else "User memory: empty."
    return SYSTEM_PROMPT_TEMPLATE.format(today=today, memory_section=memory_section)
