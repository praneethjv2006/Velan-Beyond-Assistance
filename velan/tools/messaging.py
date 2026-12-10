"""WhatsApp Desktop UI Automation messaging tool with SQLite lookup and interactive top-2 disambiguation."""

from __future__ import annotations

import asyncio
import os
import re
import time
from collections import deque
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Iterable, Optional
from urllib.parse import quote

import psutil
import pyautogui
import uiautomation as auto
from langchain_core.tools import BaseTool, tool

from velan.agent.execution import sync_checkpoint_if_active
from velan.memory.sqlite_store import SQLiteMemoryStore
from velan.tools.apps_web import wait_and_focus_window_sync
from velan.tools.desktop_control import _paste_text_preserving_clipboard

_UI_CHROME_LABELS = frozenset(
    {
        "chats",
        "contacts",
        "messages",
        "groups",
        "unread",
        "favorites",
        "favourites",
        "archived",
        "search",
        "search or start new chat",
        "new chat",
        "filter",
        "all",
        "no chats, contacts or messages found",
        "looking for messages",
        "chats, contacts and messages",
    }
)

_TIMESTAMP_RE = re.compile(
    r"^(?:\d{1,2}:\d{2}(?:\s*[ap]m)?|yesterday|today|\d{1,2}/\d{1,2}/\d{2,4}|\d+)$",
    re.IGNORECASE,
)


@dataclass
class WhatsAppCandidate:
    """A visible contact/chat search result in WhatsApp Desktop."""

    name: str
    center_x: Optional[int] = None
    center_y: Optional[int] = None
    score: float = 0.0


@dataclass
class PendingWhatsAppSelection:
    """Stores pending WhatsApp search candidates while waiting for user choice."""

    query: str
    message: str
    send: bool
    candidates: list[WhatsAppCandidate]


DEFAULT_FREQUENT_CONTACTS: tuple[str, ...] = (
    "Manasa",
    "Maruthi",
    "Chill Vibes Club",
    "Rohit",
    "Prathvik",
    "Gowtham",
    "Akash",
    "Viswateja",
    "Suhasini",
)

# Common English STT (Moonshine / Whisper) phonetic mishearings for frequent Indian contacts & groups
_FREQUENT_CONTACT_ALIASES: dict[str, str] = {
    # Manasa
    "manasa": "Manasa",
    "mariassa": "Manasa",
    "marisa": "Manasa",
    "marissa": "Manasa",
    "manasah": "Manasa",
    "manasha": "Manasa",
    "monasa": "Manasa",
    "monassa": "Manasa",
    "maansa": "Manasa",
    "manassa": "Manasa",
    "minasa": "Manasa",
    "manas": "Manasa",
    # Maruthi
    "maruthi": "Maruthi",
    "maruti": "Maruthi",
    "marooti": "Maruthi",
    "maruthee": "Maruthi",
    "marudi": "Maruthi",
    "marudy": "Maruthi",
    "marathi": "Maruthi",
    "maruthy": "Maruthi",
    "maruthe": "Maruthi",
    # Chill Vibes Club
    "chill vibes club": "Chill Vibes Club",
    "chill vibe club": "Chill Vibes Club",
    "chill vibes": "Chill Vibes Club",
    "chillvibes club": "Chill Vibes Club",
    "chill wives club": "Chill Vibes Club",
    "chill wife club": "Chill Vibes Club",
    "chillwise club": "Chill Vibes Club",
    "chill vibes clap": "Chill Vibes Club",
    "chill vibe": "Chill Vibes Club",
    # Rohit
    "rohit": "Rohit",
    "roheet": "Rohit",
    "rowhit": "Rohit",
    "rohith": "Rohit",
    "rohet": "Rohit",
    "royt": "Rohit",
    # Prathvik
    "prathvik": "Prathvik",
    "prathik": "Prathvik",
    "pratik": "Prathvik",
    "prathwik": "Prathvik",
    "pratvik": "Prathvik",
    "prateek": "Prathvik",
    "prathweek": "Prathvik",
    "prathveek": "Prathvik",
    "pradvik": "Prathvik",
    "prathvi": "Prathvik",
    # Gowtham
    "gowtham": "Gowtham",
    "gautam": "Gowtham",
    "goutham": "Gowtham",
    "gowtam": "Gowtham",
    "gautham": "Gowtham",
    "gotam": "Gowtham",
    "gowthum": "Gowtham",
    "gaudam": "Gowtham",
    # Akash
    "akash": "Akash",
    "aakash": "Akash",
    "akask": "Akash",
    "akhash": "Akash",
    "akosh": "Akash",
    "akas": "Akash",
    "akashh": "Akash",
    # Viswateja
    "viswateja": "Viswateja",
    "vishwateja": "Viswateja",
    "viswa teja": "Viswateja",
    "vishwa teja": "Viswateja",
    "viswatej": "Viswateja",
    "vishwatej": "Viswateja",
    "vishva teja": "Viswateja",
    "visva teja": "Viswateja",
    "viswa taja": "Viswateja",
    "bishwateja": "Viswateja",
    # Suhasini
    "suhasini": "Suhasini",
    "suhasni": "Suhasini",
    "suhashini": "Suhasini",
    "sohasini": "Suhasini",
    "suhasinee": "Suhasini",
    "suhaseeni": "Suhasini",
    "suhasani": "Suhasini",
    "suhaseni": "Suhasini",
}

_PRESERVE_EXACT_NON_ALIASES = frozenset({"manasar", "manish", "mom", "dad"})


def _consonant_skeleton(text: str) -> str:
    """Reduce a name to normalized consonant skeleton for phonetic STT matching."""
    low = re.sub(r"[^a-z]", "", text.lower())
    low = low.replace("ph", "f").replace("gh", "g").replace("kh", "k").replace("th", "t").replace("sh", "s").replace("bh", "b").replace("dh", "d").replace("w", "v").replace("q", "k").replace("c", "k").replace("z", "s")
    low = re.sub(r"(.)\1+", r"\1", low)
    skeleton = re.sub(r"[aeiouyh]", "", low)
    return skeleton or low


def normalize_whatsapp_recipient(
    raw_recipient: str,
    known_contacts: Optional[Iterable[str]] = None,
) -> str:
    """Resolve STT phonetic misspellings (e.g. 'mariassa' -> 'Manasa') to canonical WhatsApp contacts."""
    cleaned = re.sub(r"\s+", " ", (raw_recipient or "").strip()).strip("\"'.,!?")
    if not cleaned:
        return cleaned
    norm = re.sub(r"[^\w\s]", "", cleaned.lower()).strip()
    norm = re.sub(r"\s+", " ", norm)
    if not norm or norm in _PRESERVE_EXACT_NON_ALIASES:
        return cleaned

    if norm in _FREQUENT_CONTACT_ALIASES:
        return _FREQUENT_CONTACT_ALIASES[norm]

    candidates: list[str] = list(dict.fromkeys([*(known_contacts or DEFAULT_FREQUENT_CONTACTS)]))
    for contact in candidates:
        c_norm = re.sub(r"[^\w\s]", "", contact.lower()).strip()
        if norm == c_norm:
            return contact

    if _extract_phone_digits(cleaned) is not None or len(norm) < 4:
        return cleaned

    in_skel = _consonant_skeleton(norm)
    best_contact: Optional[str] = None
    best_score = 0.0
    for contact in candidates:
        c_low = re.sub(r"[^\w\s]", "", contact.lower()).strip()
        if not c_low or abs(len(c_low) - len(norm)) > 5:
            continue
        char_sim = SequenceMatcher(None, norm, c_low).ratio()
        skel_sim = SequenceMatcher(None, in_skel, _consonant_skeleton(c_low)).ratio()
        score = max(char_sim, (char_sim * 0.55) + (skel_sim * 0.45))
        if norm[0] == c_low[0] and score >= 0.72:
            score += 0.05
        if score > best_score:
            best_score = score
            best_contact = contact

    if best_contact is not None and best_score >= 0.78:
        return best_contact
    return cleaned


class WhatsAppSessionManager:
    """Tracks pending WhatsApp contact disambiguation across voice/text turns."""

    def __init__(self) -> None:
        self.pending: Optional[PendingWhatsAppSelection] = None
        self.last_recipient: Optional[str] = None
        self.last_phone: Optional[str] = None

    def record_last_recipient(self, recipient: str, phone: Optional[str] = None) -> None:
        clean = (recipient or "").strip()
        if clean:
            self.last_recipient = clean
            if phone:
                self.last_phone = phone

    def resolve_follow_up_recipient(self, recipient: str) -> str:
        raw = (recipient or "").strip()
        low = re.sub(r"[^\w\s]", "", raw.lower()).strip()
        if (
            not low
            or low in {"same", "same person", "same contact", "him", "her", "them", "that person", "that contact", "previous", "last person", "last contact"}
        ) and self.last_recipient:
            return self.last_recipient
        return raw

    def has_pending(self) -> bool:
        return self.pending is not None and len(self.pending.candidates) > 0

    def clear(self) -> None:
        self.pending = None

    def resolve_user_choice(self, text: str) -> tuple[str, Optional[WhatsAppCandidate]]:
        """Match user input against pending candidates.

        Returns ("selected", candidate), ("cancel", None), or ("unrelated", None).
        """
        if not self.has_pending():
            return "unrelated", None
        assert self.pending is not None
        candidates = self.pending.candidates

        cleaned = re.sub(r"[^\w\s']", " ", text.strip().lower())
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if not cleaned:
            return "unrelated", None

        tokens = cleaned.split()
        cancel_words = {"no", "nope", "cancel", "neither", "none", "nevermind", "abort", "skip"}
        if cleaned in {"never mind", "forget it", "don't send", "dont send"} or any(
            t in cancel_words for t in tokens
        ):
            return "cancel", None

        # Explicit ordinal selection: check strict ordinals before ambiguous words like "one" in "the second one"
        if any(t in {"second", "2nd", "2"} for t in tokens) and len(candidates) >= 2:
            return "selected", candidates[1]
        if any(t in {"first", "1st", "1", "top"} for t in tokens):
            return "selected", candidates[0]
        if any(t in {"two"} for t in tokens) and len(candidates) >= 2:
            return "selected", candidates[1]
        if any(t in {"one"} for t in tokens):
            return "selected", candidates[0]

        # Single-candidate affirmative confirmation ("yes", "ok", "send it")
        if len(candidates) == 1 and any(
            t in {"yes", "yeah", "yep", "ok", "okay", "sure", "confirm", "send", "go"} for t in tokens
        ):
            return "selected", candidates[0]

        # Strip polite wrappers like "send to", "choose", "pick", "the", "one"
        stripped = re.sub(
            r"^(?:please\s+)?(?:send\s+(?:it\s+)?to|message|text|choose|pick|select|use)\s+",
            "",
            cleaned,
        )
        stripped = re.sub(r"\b(?:the|one|contact|person|please)\b", "", stripped)
        stripped = re.sub(r"\s+", " ", stripped).strip()
        if not stripped:
            return "unrelated", None

        best_cand: Optional[WhatsAppCandidate] = None
        best_sim = 0.0
        corrected_stripped = normalize_whatsapp_recipient(
            stripped, [c.name for c in candidates]
        ).lower()
        for cand in candidates:
            clow = cand.name.lower()
            if stripped == clow or corrected_stripped == clow:
                return "selected", cand
            if stripped in clow or clow in stripped:
                sim = 0.90
            else:
                sim = max(
                    SequenceMatcher(None, stripped, clow).ratio(),
                    SequenceMatcher(None, corrected_stripped, clow).ratio(),
                )
                # Also compare against first word of contact name (e.g. "Manasa" vs "Manasa Office")
                first_tok = clow.split()[0] if clow.split() else clow
                sim = max(
                    sim,
                    SequenceMatcher(None, stripped, first_tok).ratio(),
                    SequenceMatcher(None, corrected_stripped, first_tok).ratio(),
                )
            if sim > best_sim:
                best_sim = sim
                best_cand = cand

        if best_cand is not None and best_sim >= 0.60:
            return "selected", best_cand

        return "unrelated", None

    async def complete_pending_choice(self, candidate: WhatsAppCandidate) -> str:
        """Click the user-chosen WhatsApp candidate and draft/send the pending message."""
        assert self.pending is not None
        pending = self.pending
        self.pending = None
        if candidate.center_x is None or candidate.center_y is None:
            res = await asyncio.to_thread(
                _send_whatsapp_sync,
                candidate.name,
                pending.message,
                pending.send,
                self.last_phone,
            )
        else:
            res = await asyncio.to_thread(
                _complete_whatsapp_candidate_sync,
                candidate,
                pending.query,
                pending.message,
                pending.send,
            )
        if not res.startswith(("No ", "Searched for", "Launched WhatsApp", "WhatsApp ", "Could not ")):
            self.record_last_recipient(candidate.name, self.last_phone)
        return res


def _extract_phone_digits(recipient: str) -> Optional[str]:
    """Return normalized phone digits if recipient looks like a phone number."""
    stripped = recipient.strip()
    if any(ch.isalpha() for ch in stripped):
        return None
    digits = re.sub(r"\D", "", stripped)
    return digits if len(digits) >= 10 else None


async def _lookup_saved_contact_phone(
    sqlite_store: Optional[SQLiteMemoryStore],
    recipient: str,
) -> Optional[str]:
    """Look up a saved contact phone number in SQLite long-term memory by recipient name."""
    if sqlite_store is None:
        return None
    target = recipient.strip().lower()
    if not target:
        return None
    rows = await sqlite_store.search_facts(target, limit=10)
    for row in rows:
        key = str(row.get("key", "")).lower()
        val = str(row.get("value", ""))
        if target in key or key in target:
            digits = _extract_phone_digits(val)
            if digits is not None:
                return digits
    return None


def _whatsapp_pids() -> set[int]:
    pids: set[int] = set()
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            pname = (proc.info.get("name") or "").lower()
            if "whatsapp" in pname:
                pids.add(int(proc.info["pid"]))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return pids


def _find_whatsapp_window(timeout_s: float = 6.0) -> Optional[auto.WindowControl]:
    """Wait for and return the actual WhatsApp Desktop window (verified by process ID)."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        wa_pids = _whatsapp_pids()
        root = auto.GetRootControl()
        for child in root.GetChildren():
            try:
                name = (child.Name or "").lower()
                pid = child.ProcessId
                is_wa_proc = pid in wa_pids if wa_pids else ("whatsapp" in name)
                if is_wa_proc and (
                    "whatsapp" in name
                    or "applicationframewindow" in (child.ClassName or "").lower()
                    or "winui" in (child.ClassName or "").lower()
                    or pid in wa_pids
                ):
                    rect = child.BoundingRectangle
                    if rect and rect.width() > 200 and rect.height() > 200:
                        try:
                            child.SetActive()
                            child.SetFocus()
                        except Exception:
                            pass
                        return child
            except Exception:
                continue
        time.sleep(0.15)
    return None


def _walk_uia_descendants(
    root: auto.Control,
    max_depth: int = 28,
    max_nodes: int = 1600,
) -> list[tuple[int, auto.Control]]:
    """Breadth-first traversal up to max_depth (handles deep WebView2 WhatsApp.Root.exe trees)."""
    results: list[tuple[int, auto.Control]] = []
    queue: deque[tuple[int, auto.Control]] = deque([(0, root)])
    while queue and len(results) < max_nodes:
        depth, ctrl = queue.popleft()
        results.append((depth, ctrl))
        if depth >= max_depth:
            continue
        try:
            for ch in ctrl.GetChildren():
                queue.append((depth + 1, ch))
        except Exception:
            continue
    return results


def _is_login_screen(nodes: Iterable[tuple[int, auto.Control]]) -> bool:
    hints = ("link with phone number", "scan qr", "log in to whatsapp", "get started")
    for _, ctrl in nodes:
        try:
            name = (ctrl.Name or "").lower()
            if any(h in name for h in hints):
                return True
        except Exception:
            continue
    return False


def _click_rect_center(ctrl: auto.Control) -> bool:
    try:
        rect = ctrl.BoundingRectangle
        if rect and rect.width() > 4 and rect.height() > 4:
            cx = (rect.left + rect.right) // 2
            cy = (rect.top + rect.bottom) // 2
            auto.Click(cx, cy)
            return True
    except Exception:
        pass
    try:
        ctrl.Click(simulateMove=False)
        return True
    except Exception:
        return False


def _find_search_box(
    nodes: list[tuple[int, auto.Control]],
    win_rect: auto.Rect,
) -> Optional[auto.Control]:
    left_limit = win_rect.left + int(win_rect.width() * 0.45)
    for _, ctrl in nodes:
        try:
            ct = ctrl.ControlTypeName
            if ct not in ("EditControl", "DocumentControl"):
                continue
            name = (ctrl.Name or "").lower()
            aid = (ctrl.AutomationId or "").lower()
            rect = ctrl.BoundingRectangle
            if not rect or rect.width() <= 10 or rect.left > left_limit:
                continue
            if "search" in name or "search" in aid or "chat" in name:
                return ctrl
        except Exception:
            continue
    return None


def _clean_candidate_name(raw_name: str) -> str:
    """Normalize a WhatsApp row/text label to a concise contact display name."""
    text = re.sub(r"\s+", " ", raw_name).strip()
    if not text:
        return ""
    # Strip trailing ", 10:30 AM, ..." or " - 10:30 AM" status suffixes if present
    text = re.split(r"\s*,\s*(?:\d{1,2}:\d{2}|yesterday|today)\b", text, maxsplit=1, flags=re.IGNORECASE)[0]
    text = re.sub(r"\s+\d{1,2}:\d{2}(?:\s*[ap]m)?\b.*$", "", text, flags=re.IGNORECASE).strip()
    return text[:60].strip(" ,-|")


def _find_matching_contact_control(
    nodes: list[tuple[int, auto.Control]],
    win_rect: auto.Rect,
    recipient: str,
) -> Optional[auto.Control]:
    """Find the best visible contact row/item in the left chat-list pane matching recipient."""
    target = recipient.strip().lower()
    left_limit = win_rect.left + int(win_rect.width() * 0.48)
    top_min = win_rect.top + 80  # skip window title bar / top search bar

    best_score = -1
    best_ctrl: Optional[auto.Control] = None

    for _, ctrl in nodes:
        try:
            ct = ctrl.ControlTypeName
            if ct in ("EditControl", "DocumentControl", "WindowControl"):
                continue
            name = (ctrl.Name or "").strip()
            if not name:
                continue
            low = name.lower()
            if target not in low:
                continue
            rect = ctrl.BoundingRectangle
            if not rect or rect.width() < 20 or rect.height() < 12:
                continue
            if rect.left > left_limit or rect.top < top_min:
                continue

            # Score: exact match > word-start match > substring; prefer row/button/listitem controls
            score = 1
            if low == target:
                score += 10
            elif low.startswith(target):
                score += 6
            elif re.search(rf"\b{re.escape(target)}\b", low):
                score += 4
            if ct in ("ListItemControl", "ButtonControl", "GroupControl"):
                score += 3
            if rect.height() >= 36:
                score += 2  # full contact row rather than tiny inner text span

            if score > best_score:
                best_score = score
                best_ctrl = ctrl
        except Exception:
            continue

    return best_ctrl


def _collect_top_whatsapp_candidates(
    nodes: list[tuple[int, auto.Control]],
    win_rect: Any,
    recipient: str,
    search_box_rect: Any = None,
    limit: int = 2,
) -> list[WhatsAppCandidate]:
    """Collect the top 1-2 visible chat/contact results below the WhatsApp search box."""
    target = recipient.strip().lower()
    left_limit = win_rect.left + int(win_rect.width() * 0.48)
    top_min = (search_box_rect.bottom + 4) if search_box_rect is not None else (win_rect.top + 125)

    # First gather row containers and/or contact text nodes in the left results list
    raw_items: list[tuple[int, int, int, str, int, int]] = []
    # tuple: (top, is_row_container, fuzzy_rank, clean_name, cx, cy)
    for _, ctrl in nodes:
        try:
            ct = ctrl.ControlTypeName
            if ct in ("EditControl", "DocumentControl", "WindowControl", "ScrollBarControl", "ImageControl"):
                continue
            rect = ctrl.BoundingRectangle
            if not rect or rect.width() < 24 or rect.height() < 12:
                continue
            if rect.left > left_limit or rect.top < top_min:
                continue
            raw_name = (ctrl.Name or "").strip()
            clean = _clean_candidate_name(raw_name)
            if not clean or len(clean) < 2:
                continue
            low = clean.lower()
            if low in _UI_CHROME_LABELS or _TIMESTAMP_RE.match(low):
                continue
            if low == target:
                # Could be the search query echo chip or an exact match
                if ct in ("EditControl", "DocumentControl"):
                    continue

            is_row = 1 if (ct in ("ListItemControl", "ButtonControl", "GroupControl") and rect.height() >= 32) else 0
            sim = SequenceMatcher(None, target, low).ratio()
            if target in low or low in target:
                sim = max(sim, 0.85)
            cx = (rect.left + rect.right) // 2
            cy = (rect.top + rect.bottom) // 2
            raw_items.append((rect.top, is_row, round(sim * 100), clean, cx, cy))
        except Exception:
            continue

    if not raw_items:
        return []

    # Sort top-to-bottom, preferring row containers within the same 28px vertical band
    raw_items.sort(key=lambda item: (item[0] // 28, -item[1], -item[2], item[0]))

    deduped: list[WhatsAppCandidate] = []
    seen_names: set[str] = set()
    seen_bands: set[int] = set()
    for top, _is_row, sim_pct, clean, cx, cy in raw_items:
        band = top // 28
        key = clean.lower()
        if band in seen_bands or key in seen_names:
            continue
        seen_bands.add(band)
        seen_names.add(key)
        deduped.append(
            WhatsAppCandidate(name=clean, center_x=cx, center_y=cy, score=sim_pct / 100.0)
        )
        if len(deduped) >= limit:
            break

    return deduped


def _find_message_input(
    nodes: list[tuple[int, auto.Control]],
    win_rect: auto.Rect,
) -> Optional[auto.Control]:
    """Find the message composer EditControl/DocumentControl in the right chat pane."""
    right_min = win_rect.left + int(win_rect.width() * 0.30)
    bottom_min = win_rect.top + int(win_rect.height() * 0.55)

    fallback: Optional[auto.Control] = None
    for _, ctrl in nodes:
        try:
            ct = ctrl.ControlTypeName
            if ct not in ("EditControl", "DocumentControl"):
                continue
            rect = ctrl.BoundingRectangle
            if not rect or rect.width() < 40 or rect.left < right_min:
                continue
            name = (ctrl.Name or "").lower()
            aid = (ctrl.AutomationId or "").lower()
            if any(tok in name or tok in aid for tok in ("type a message", "message", "compose")):
                return ctrl
            if rect.top >= bottom_min:
                fallback = ctrl
        except Exception:
            continue
    return fallback


def _find_send_button(
    nodes: list[tuple[int, auto.Control]],
    win_rect: auto.Rect,
) -> Optional[auto.Control]:
    right_min = win_rect.left + int(win_rect.width() * 0.55)
    bottom_min = win_rect.top + int(win_rect.height() * 0.65)
    for _, ctrl in nodes:
        try:
            if ctrl.ControlTypeName != "ButtonControl":
                continue
            name = (ctrl.Name or "").lower()
            aid = (ctrl.AutomationId or "").lower()
            rect = ctrl.BoundingRectangle
            if not rect or rect.left < right_min or rect.top < bottom_min:
                continue
            if "send" in name or "send" in aid:
                return ctrl
        except Exception:
            continue
    return None


def _deliver_message_in_open_chat(
    win: auto.WindowControl,
    win_rect: auto.Rect,
    recipient_label: str,
    message: str,
    send: bool,
) -> str:
    sync_checkpoint_if_active()
    chat_nodes = _walk_uia_descendants(win, max_depth=28, max_nodes=1600)
    msg_box = _find_message_input(chat_nodes, win_rect)
    if msg_box is not None:
        _click_rect_center(msg_box)
        time.sleep(0.1)

    sync_checkpoint_if_active()
    _paste_text_preserving_clipboard(message)
    if send:
        sync_checkpoint_if_active()
        send_btn = _find_send_button(chat_nodes, win_rect)
        if send_btn is not None:
            _click_rect_center(send_btn)
        else:
            pyautogui.press("enter")
        return f"Sent WhatsApp message to '{recipient_label}'."

    return f"Drafted WhatsApp message to '{recipient_label}' in the message box (not sent yet)."


def _complete_whatsapp_candidate_sync(
    candidate: WhatsAppCandidate,
    original_query: str,
    message: str,
    send: bool,
) -> str:
    """Click the chosen candidate in WhatsApp Desktop and draft/send the message."""
    sync_checkpoint_if_active()
    with auto.UIAutomationInitializerInThread():
        wait_and_focus_window_sync("whatsapp", timeout_s=3.0)
        win = _find_whatsapp_window(timeout_s=4.0)
        if win is None:
            return "Could not find WhatsApp Desktop window to complete the message."
        win_rect = win.BoundingRectangle
        if not win_rect:
            return "WhatsApp window bounding rectangle is unavailable."

        nodes = _walk_uia_descendants(win, max_depth=28, max_nodes=1600)
        contact_ctrl = _find_matching_contact_control(nodes, win_rect, candidate.name)
        if contact_ctrl is not None:
            sync_checkpoint_if_active()
            _click_rect_center(contact_ctrl)
            time.sleep(0.45)
        elif candidate.center_x is not None and candidate.center_y is not None:
            sync_checkpoint_if_active()
            auto.Click(candidate.center_x, candidate.center_y)
            time.sleep(0.45)
        else:
            # Re-search by candidate name as fallback
            search_box = _find_search_box(nodes, win_rect)
            if search_box is not None:
                _click_rect_center(search_box)
            else:
                pyautogui.hotkey("ctrl", "f")
            time.sleep(0.15)
            pyautogui.hotkey("ctrl", "a")
            pyautogui.press("backspace")
            _paste_text_preserving_clipboard(candidate.name or original_query)
            time.sleep(0.85)
            nodes_after = _walk_uia_descendants(win, max_depth=28, max_nodes=1600)
            contact_ctrl = _find_matching_contact_control(nodes_after, win_rect, candidate.name)
            if contact_ctrl is None:
                return f"Could not select '{candidate.name}' in WhatsApp Desktop."
            _click_rect_center(contact_ctrl)
            time.sleep(0.45)

        return _deliver_message_in_open_chat(win, win_rect, candidate.name, message, send)


def _send_whatsapp_sync(
    recipient: str,
    message: str,
    send: bool,
    resolved_phone: Optional[str] = None,
    session_manager: Optional[WhatsAppSessionManager] = None,
) -> str:
    """Open WhatsApp Desktop, locate the recipient (or top 1-2 candidates), and draft/send."""
    if not recipient.strip() or not message.strip():
        return "Both recipient and message are required."

    sync_checkpoint_if_active()
    phone = resolved_phone or _extract_phone_digits(recipient)
    with auto.UIAutomationInitializerInThread():
        if phone is not None:
            sync_checkpoint_if_active()
            uri = f"whatsapp://send?phone={phone}&text={quote(message)}"
            try:
                os.startfile(uri)  # type: ignore[attr-defined]
            except OSError as exc:
                return f"Could not launch WhatsApp URI: {exc}. Ensure WhatsApp Desktop is installed."

            wait_and_focus_window_sync("whatsapp", timeout_s=6.0)
            sync_checkpoint_if_active()
            win = _find_whatsapp_window(timeout_s=5.0)
            if win is None:
                return "WhatsApp opened via link, but the window was not detected."

            nodes = _walk_uia_descendants(win, max_depth=16, max_nodes=800)
            if _is_login_screen(nodes):
                return "WhatsApp Desktop is not signed in. Please link your device first."

            time.sleep(0.7)
            sync_checkpoint_if_active()
            if send:
                win_rect = win.BoundingRectangle
                send_btn = _find_send_button(nodes, win_rect) if win_rect else None
                if send_btn is not None:
                    _click_rect_center(send_btn)
                else:
                    pyautogui.press("enter")
                return f"Sent WhatsApp message to {recipient}."
            return f"Drafted WhatsApp message for {recipient} in the chat input box (not sent yet)."

        # Contact name flow
        sync_checkpoint_if_active()
        focused = wait_and_focus_window_sync("whatsapp", timeout_s=0.4)
        if not focused:
            try:
                os.startfile("whatsapp:")  # type: ignore[attr-defined]
            except OSError as exc:
                return (
                    f"Could not launch WhatsApp Desktop ({exc}). "
                    "You can also use WhatsApp Web at https://web.whatsapp.com via browser tools."
                )
            wait_and_focus_window_sync("whatsapp", timeout_s=6.0)

        sync_checkpoint_if_active()
        win = _find_whatsapp_window(timeout_s=5.0)
        if win is None:
            return "Launched WhatsApp, but its window did not appear in time."

        win_rect = win.BoundingRectangle
        if not win_rect:
            return "WhatsApp window bounding rectangle is unavailable."

        nodes = _walk_uia_descendants(win, max_depth=28, max_nodes=1600)
        if _is_login_screen(nodes):
            return "WhatsApp Desktop is not signed in. Please scan the QR / link your phone first."

        search_box = _find_search_box(nodes, win_rect)
        search_box_rect = None
        sync_checkpoint_if_active()
        if search_box is not None:
            search_box_rect = search_box.BoundingRectangle
            _click_rect_center(search_box)
        else:
            pyautogui.hotkey("ctrl", "f")

        time.sleep(0.15)
        pyautogui.hotkey("ctrl", "a")
        pyautogui.press("backspace")
        _paste_text_preserving_clipboard(recipient.strip())
        time.sleep(0.95)
        sync_checkpoint_if_active()

        # Re-scan UIA tree after search results appear
        nodes_after = _walk_uia_descendants(win, max_depth=28, max_nodes=1600)
        contact_ctrl = _find_matching_contact_control(nodes_after, win_rect, recipient)
        if contact_ctrl is not None:
            sync_checkpoint_if_active()
            _click_rect_center(contact_ctrl)
            time.sleep(0.45)
            return _deliver_message_in_open_chat(win, win_rect, recipient, message, send)

        # No exact substring match -> surface top 1 or 2 search results for user choice
        candidates = _collect_top_whatsapp_candidates(
            nodes_after,
            win_rect,
            recipient,
            search_box_rect=search_box_rect,
            limit=2,
        )
        if candidates:
            if session_manager is not None:
                session_manager.pending = PendingWhatsAppSelection(
                    query=recipient.strip(),
                    message=message,
                    send=send,
                    candidates=candidates,
                )
            if len(candidates) == 1:
                return (
                    f"No exact match for '{recipient}'. The top WhatsApp result is 1. {candidates[0].name}. "
                    "Say the name or 'first' to send to them."
                )
            return (
                f"No exact match for '{recipient}'. Top WhatsApp results are: "
                f"1. {candidates[0].name}, 2. {candidates[1].name}. "
                "Say the contact name, 'first', or 'second'."
            )

        return (
            f"Searched for '{recipient}' in WhatsApp Desktop, but no matching chats or results appeared. "
            "You can save their phone number with remember_fact (e.g. 'Mom phone: +91...') "
            "or select the chat in WhatsApp."
        )


def build_messaging_tools(
    sqlite_store: Optional[SQLiteMemoryStore] = None,
    frequent_contacts: Optional[Iterable[str]] = None,
) -> tuple[list[BaseTool], WhatsAppSessionManager]:
    """Create messaging automation tools and pending-selection manager."""
    wa_manager = WhatsAppSessionManager()
    contact_roster: tuple[str, ...] = tuple(frequent_contacts or DEFAULT_FREQUENT_CONTACTS)

    @tool
    async def send_whatsapp_message(
        recipient: str,
        message: str,
        send: bool = False,
        selection: Optional[str] = None,
    ) -> str:
        """Open WhatsApp Desktop, find recipient (name, SQLite contact, phone, 'same person'/'him'/'her', or pending selection), and type/send message. Set send=True only if the user explicitly asked to send."""
        if selection and wa_manager.has_pending():
            kind, cand = wa_manager.resolve_user_choice(selection)
            if kind == "selected" and cand is not None:
                return await wa_manager.complete_pending_choice(cand)
            if kind == "cancel":
                wa_manager.clear()
                return "Cancelled the WhatsApp message."
        if wa_manager.has_pending():
            assert wa_manager.pending is not None
            if message and message.strip() and message.strip() != wa_manager.pending.message:
                wa_manager.clear()
            else:
                kind, cand = wa_manager.resolve_user_choice(recipient)
                if kind == "selected" and cand is not None:
                    return await wa_manager.complete_pending_choice(cand)

        resolved_target = wa_manager.resolve_follow_up_recipient(recipient)
        resolved_target = normalize_whatsapp_recipient(resolved_target, contact_roster)
        resolved_phone = await _lookup_saved_contact_phone(sqlite_store, resolved_target)
        if resolved_phone is not None:
            res = await asyncio.to_thread(_send_whatsapp_sync, resolved_target, message, send, resolved_phone)
        else:
            res = await asyncio.to_thread(
                _send_whatsapp_sync,
                resolved_target,
                message,
                send,
                None,
                wa_manager,
            )
        if not res.startswith(("No exact match", "Searched for", "Launched WhatsApp", "WhatsApp ", "Could not ")):
            wa_manager.record_last_recipient(resolved_target, resolved_phone)
        return res

    return [send_whatsapp_message], wa_manager
