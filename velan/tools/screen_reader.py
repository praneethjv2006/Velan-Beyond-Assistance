"""Ultra-fast Windows screen capture, UIA element extraction, WinRT OCR, and click-by-ID automation."""

from __future__ import annotations

import asyncio
import base64
import ctypes
import difflib
import io
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Literal, Optional

import httpx
import numpy as np
from langchain_core.tools import BaseTool, tool
from PIL import Image

from velan.config import VelanSettings

# Ensure 1:1 physical pixel alignment across Win32 rects, mss, UIA, and PyAutoGUI on scaled displays.
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

_OCR_LOCK = threading.Lock()
_RAPID_OCR_ENGINE: Any = None
_WINRT_OCR_ENGINE: Any = None
_WINRT_CHECKED = False


@dataclass(frozen=True)
class ScreenElement:
    """Interactive UI or OCR element mapped to absolute screen coordinates."""

    element_id: int
    role: str
    label: str
    x: int
    y: int
    source: str  # "uia" or "ocr"


_CAPTION_UI_LABELS = frozenset({"minimize", "maximize", "restore", "close", "system"})
_ORDINAL_QUERY_RE = re.compile(
    r"^(?:the\s+)?(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th)\s+(?:video|file|item|link|tab|result|option)s?$",
    re.IGNORECASE,
)
_ORDINAL_MAP = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4, "fifth": 5, "5th": 5}


def _is_noise_ocr_label(text: str) -> bool:
    """Filter out line-number gutter clutter, 1-2 char symbols, and pure digit badges."""
    t = text.strip()
    if len(t) <= 2:
        return True
    if re.fullmatch(r"[\d\s.,:%+\-*/|#><()\[\]{}]+", t):
        return True
    # Common Consolas 100-series line number OCR artifacts like 'lee', 'lei', 'le2', 'leg'
    if re.fullmatch(r"le[a-z0-9]", t.lower()):
        return True
    return False


def _clean_screen_target_query(query: str) -> str:
    """Strip conversational filler like 'open', 'the', 'my', 'file', 'on screen' from a click query."""
    q = query.strip().rstrip(".!?").strip()
    q = re.sub(r"^(?:the|my|this|that)\s+", "", q, flags=re.IGNORECASE)
    q = re.sub(r"\s+(?:in\s+(?:vs\s*code|vscode|chrome|edge)|on\s+(?:my\s+)?screen)$", "", q, flags=re.IGNORECASE)
    q = re.sub(r"\s+(?:file|tab|link|video|button)$", "", q, flags=re.IGNORECASE)
    return q.strip()


class ScreenElementRegistry:
    """Holds clickable elements from the latest screen inspection."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._window_title: str = ""
        self._captured_at: float = 0.0
        self._elements: dict[int, ScreenElement] = {}

    def update(self, window_title: str, elements: list[ScreenElement]) -> None:
        with self._lock:
            self._window_title = window_title
            self._captured_at = time.monotonic()
            self._elements = {el.element_id: el for el in elements}

    @property
    def window_title(self) -> str:
        with self._lock:
            return self._window_title

    def is_fresh(self, max_age_s: float = 20.0) -> bool:
        with self._lock:
            return bool(self._elements) and (time.monotonic() - self._captured_at) <= max_age_s

    def get(self, element_id: int) -> Optional[ScreenElement]:
        with self._lock:
            return self._elements.get(element_id)

    def find_by_label(self, query: str) -> Optional[ScreenElement]:
        raw_q = query.strip().lower()
        if not raw_q:
            return None
        with self._lock:
            candidates = list(self._elements.values())

        m_ord = _ORDINAL_QUERY_RE.fullmatch(raw_q)
        if m_ord:
            idx = _ORDINAL_MAP[m_ord.group(1).lower()]
            content_items = [
                el
                for el in candidates
                if el.label.lower() not in _CAPTION_UI_LABELS
                and not el.label.lower().startswith("file edit selection")
            ]
            if "file" in raw_q:
                file_items = [el for el in content_items if el.role == "file" or "." in el.label]
                if len(file_items) >= idx:
                    return file_items[idx - 1]
            if len(content_items) >= idx:
                return content_items[idx - 1]
            return None

        cleaned_q = _clean_screen_target_query(raw_q).lower()
        q = cleaned_q or raw_q
        q_alnum = re.sub(r"[^a-z0-9]", "", q)

        best: Optional[ScreenElement] = None
        best_score = 0.0
        for el in candidates:
            lbl = el.label.lower()
            lbl_alnum = re.sub(r"[^a-z0-9]", "", lbl)
            if lbl == q or (q_alnum and lbl_alnum == q_alnum):
                return el
            if q in lbl or (q_alnum and len(q_alnum) >= 4 and q_alnum in lbl_alnum):
                score = 0.90 + min(0.09, len(q_alnum or q) / max(1, len(lbl_alnum or lbl)) * 0.09)
            elif lbl in q and len(lbl) >= 4:
                score = 0.78
            else:
                score = max(
                    difflib.SequenceMatcher(None, q, lbl).ratio(),
                    difflib.SequenceMatcher(None, q_alnum, lbl_alnum).ratio() if (q_alnum and lbl_alnum) else 0.0,
                )
            # Slightly prefer semantic UIA controls and file/tab labels over random editor lines
            if el.source == "uia":
                score += 0.02
            if "." in lbl and "." in q:
                score += 0.03
            if score > best_score:
                best_score = score
                best = el
        return best if best_score >= 0.48 else None


_SCREEN_REGISTRY = ScreenElementRegistry()


def get_cached_screen_element(element_id: int) -> Optional[ScreenElement]:
    """Return cached ScreenElement by ID for safety evaluation or clicking."""
    return _SCREEN_REGISTRY.get(element_id)


def _get_rapid_ocr_engine() -> Any:
    """Lazy-load RapidOCR only as fallback when WinRT OCR is unavailable."""
    global _RAPID_OCR_ENGINE
    if _RAPID_OCR_ENGINE is not None:
        return _RAPID_OCR_ENGINE
    with _OCR_LOCK:
        if _RAPID_OCR_ENGINE is None:
            from rapidocr_onnxruntime import RapidOCR

            _RAPID_OCR_ENGINE = RapidOCR(
                det_use_cls=False,
                use_angle_cls=False,
                intra_op_num_threads=8,
            )
    return _RAPID_OCR_ENGINE


def _get_winrt_ocr_engine() -> Any:
    """Return cached Windows Media OCR engine if WinRT bindings are installed."""
    global _WINRT_OCR_ENGINE, _WINRT_CHECKED
    if _WINRT_CHECKED:
        return _WINRT_OCR_ENGINE
    with _OCR_LOCK:
        if not _WINRT_CHECKED:
            _WINRT_CHECKED = True
            try:
                from winrt.windows.media.ocr import OcrEngine

                _WINRT_OCR_ENGINE = OcrEngine.try_create_from_user_profile_languages()
            except Exception:
                _WINRT_OCR_ENGINE = None
    return _WINRT_OCR_ENGINE


def _get_active_window_info() -> tuple[int, str, Optional[tuple[int, int, int, int]]]:
    """Return (hwnd, window_title, (left, top, right, bottom)) for the best visible window."""
    try:
        import win32gui

        hwnd = win32gui.GetForegroundWindow()
        if hwnd and win32gui.IsWindowVisible(hwnd) and not win32gui.IsIconic(hwnd):
            title = (win32gui.GetWindowText(hwnd) or "").strip()
            rect = win32gui.GetWindowRect(hwnd)
            return int(hwnd), title, (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))

        # Fallback: pick top-most visible non-minimized window if foreground hwnd is empty
        best: list[tuple[int, str, tuple[int, int, int, int]]] = []

        def _enum_cb(h: int, _: Any) -> bool:
            if best:
                return False
            if win32gui.IsWindowVisible(h) and not win32gui.IsIconic(h):
                t = (win32gui.GetWindowText(h) or "").strip()
                if t and t.lower() not in {"program manager", "windows input experience"}:
                    r = win32gui.GetWindowRect(h)
                    if (r[2] - r[0]) >= 120 and (r[3] - r[1]) >= 80:
                        best.append((int(h), t, (int(r[0]), int(r[1]), int(r[2]), int(r[3]))))
                        return False
            return True

        win32gui.EnumWindows(_enum_cb, None)
        if best:
            return best[0]
    except Exception:
        pass
    return 0, "", None


def _clamp_monitor_region(
    rect: Optional[tuple[int, int, int, int]],
    virtual_monitor: dict[str, int],
    primary_monitor: dict[str, int],
) -> tuple[dict[str, int], str]:
    """Clamp a window rectangle inside virtual screen bounds, or fall back to primary monitor."""
    if rect is None:
        return dict(primary_monitor), "full_screen"

    v_left = int(virtual_monitor.get("left", 0))
    v_top = int(virtual_monitor.get("top", 0))
    v_right = v_left + int(virtual_monitor.get("width", 0))
    v_bottom = v_top + int(virtual_monitor.get("height", 0))

    left = max(v_left, rect[0])
    top = max(v_top, rect[1])
    right = min(v_right, rect[2])
    bottom = min(v_bottom, rect[3])

    width = right - left
    height = bottom - top
    if width < 40 or height < 40:
        return dict(primary_monitor), "full_screen"

    return {"left": left, "top": top, "width": width, "height": height}, "active_window"


def _capture_hwnd_printwindow(hwnd: int, rect: tuple[int, int, int, int]) -> Optional[Image.Image]:
    """Render a window offscreen using Win32 PrintWindow (handles cases where BitBlt is blocked)."""
    if not hwnd:
        return None
    width = rect[2] - rect[0]
    height = rect[3] - rect[1]
    if width < 40 or height < 40:
        return None
    try:
        import win32con
        import win32gui
        import win32ui

        hwnd_dc = win32gui.GetWindowDC(hwnd)
        mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
        save_dc = mfc_dc.CreateCompatibleDC()
        bitmap = win32ui.CreateBitmap()
        bitmap.CreateCompatibleBitmap(mfc_dc, width, height)
        save_dc.SelectObject(bitmap)
        # PW_RENDERFULLCONTENT = 2 (renders DWM/Chromium GPU windows cleanly)
        ok = ctypes.windll.user32.PrintWindow(hwnd, save_dc.GetSafeHdc(), 2)
        if not ok:
            ok = ctypes.windll.user32.PrintWindow(hwnd, save_dc.GetSafeHdc(), 0)
        bmp_info = bitmap.GetInfo()
        bmp_bits = bitmap.GetBitmapBits(True)
        img = Image.frombuffer(
            "RGB",
            (bmp_info["bmWidth"], bmp_info["bmHeight"]),
            bmp_bits,
            "raw",
            "BGRX",
            0,
            1,
        )
        win32gui.DeleteObject(bitmap.GetHandle())
        save_dc.DeleteDC()
        mfc_dc.DeleteDC()
        win32gui.ReleaseDC(hwnd, hwnd_dc)
        if ok and img.getbbox() is not None:
            return img
    except Exception:
        pass
    return None


def capture_screen_image_sync(
    target: Literal["active_window", "full_screen"] = "active_window",
) -> tuple[Image.Image, str, str, tuple[int, int]]:
    """Capture the active window or primary monitor into a PIL RGB Image.

    Returns (image, window_title, effective_target, (origin_left, origin_top)).
    """
    import mss
    from PIL import ImageGrab

    hwnd, window_title, win_rect = _get_active_window_info()

    with mss.MSS() as sct:
        monitors = sct.monitors
        virtual = monitors[0]
        primary = monitors[1] if len(monitors) > 1 else monitors[0]

        if target == "full_screen":
            region = dict(primary)
            effective_target = "full_screen"
        else:
            region, effective_target = _clamp_monitor_region(win_rect, virtual, primary)

        origin = (int(region["left"]), int(region["top"]))
        try:
            shot = sct.grab(region)
            img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
            return img, window_title, effective_target, origin
        except Exception as mss_exc:
            # Fallback 1: Pillow ImageGrab
            bbox = (
                region["left"],
                region["top"],
                region["left"] + region["width"],
                region["top"] + region["height"],
            )
            try:
                img = ImageGrab.grab(bbox=bbox, all_screens=True).convert("RGB")
                return img, window_title, effective_target, origin
            except Exception:
                pass

            # Fallback 2: Win32 PrintWindow on foreground hwnd
            if hwnd and win_rect is not None:
                pw_img = _capture_hwnd_printwindow(hwnd, win_rect)
                if pw_img is not None:
                    return pw_img, window_title, "active_window", (win_rect[0], win_rect[1])

            raise RuntimeError(f"Unable to capture desktop pixels ({mss_exc}).") from mss_exc


def _merge_tokens_into_lines(
    tokens: list[tuple[float, float, float, float, float, str]],
    max_chars: int = 1600,
) -> tuple[str, list[tuple[str, int, int]]]:
    """Group OCR tokens (y_c, x_left, x_right, y_top, y_bot, text) into reading-order lines.

    Returns (joined_text, [(line_text, center_x, center_y), ...]).
    """
    if not tokens:
        return "", []

    tokens.sort(key=lambda it: (it[0], it[1]))
    heights = sorted(max(6.0, it[4] - it[3]) for it in tokens)
    median_h = heights[len(heights) // 2]
    line_tol = max(10.0, median_h * 0.6)

    rows: list[list[tuple[float, float, float, float, str]]] = []
    row_ys: list[float] = []
    for y_c, x_l, x_r, y_t, y_b, txt in tokens:
        if rows and abs(y_c - row_ys[-1]) <= line_tol:
            rows[-1].append((x_l, x_r, y_t, y_b, txt))
            row_ys[-1] = (row_ys[-1] + y_c) * 0.5
        else:
            rows.append([(x_l, x_r, y_t, y_b, txt)])
            row_ys.append(y_c)

    joined_lines: list[str] = []
    segment_boxes: list[tuple[str, int, int]] = []
    col_gap_px = max(22.0, median_h * 1.4)

    for row in rows:
        row.sort(key=lambda t: t[0])
        segments: list[list[tuple[float, float, float, float, str]]] = [[row[0]]]
        for tok in row[1:]:
            prev_x_r = segments[-1][-1][1]
            if (tok[0] - prev_x_r) >= col_gap_px:
                segments.append([tok])
            else:
                segments[-1].append(tok)

        row_texts: list[str] = []
        for seg in segments:
            parts: list[str] = []
            prev_right: Optional[float] = None
            for x_l, x_r, _yt, _yb, txt in seg:
                if prev_right is not None:
                    gap = x_l - prev_right
                    parts.append("" if gap < 4.0 else " ")
                parts.append(txt)
                prev_right = max(prev_right or x_r, x_r)
            seg_str = "".join(parts).strip()
            if not seg_str:
                continue
            cx = int(round((seg[0][0] + seg[-1][1]) * 0.5))
            cy = int(round((min(t[2] for t in seg) + max(t[3] for t in seg)) * 0.5))
            row_texts.append(seg_str)
            segment_boxes.append((seg_str, cx, cy))

        if row_texts:
            joined_lines.append("  |  ".join(row_texts))

    text = "\n".join(joined_lines).strip()
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "\n...[truncated]"
    return text, segment_boxes


def group_ocr_results_into_lines(
    raw_results: Any,
    min_score: float = 0.45,
    max_chars: int = 1600,
) -> str:
    """Sort RapidOCR bounding boxes top-to-bottom, left-to-right into clean lines."""
    if not raw_results:
        return ""

    tokens: list[tuple[float, float, float, float, float, str]] = []
    for entry in raw_results:
        if not isinstance(entry, (list, tuple)) or len(entry) < 3:
            continue
        box, text, score = entry[0], entry[1], entry[2]
        cleaned = str(text or "").strip()
        if not cleaned:
            continue
        try:
            conf = float(score)
        except (TypeError, ValueError):
            conf = 1.0
        if conf < min_score:
            continue
        try:
            xs = [float(pt[0]) for pt in box]
            ys = [float(pt[1]) for pt in box]
            x_l, x_r = min(xs), max(xs)
            y_t, y_b = min(ys), max(ys)
            y_c = (y_t + y_b) * 0.5
        except Exception:
            x_l, x_r, y_t, y_b, y_c = 0.0, 20.0, 0.0, 14.0, 7.0
        tokens.append((y_c, x_l, x_r, y_t, y_b, cleaned))

    text, _ = _merge_tokens_into_lines(tokens, max_chars=max_chars)
    return text


async def _run_winrt_ocr_async(
    img: Image.Image,
    origin: tuple[int, int] = (0, 0),
    max_chars: int = 1600,
) -> Optional[tuple[str, list[tuple[str, int, int]]]]:
    """Run native in-process Windows WinRT OCR (~120ms for 1920x1200) returning (text, line_boxes)."""
    engine = _get_winrt_ocr_engine()
    if engine is None:
        return None
    try:
        from winrt.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
        from winrt.windows.storage.streams import DataWriter

        rgba = img.convert("RGBA")
        raw = rgba.tobytes("raw", "BGRA")
        writer = DataWriter()
        writer.write_bytes(raw)
        sbmp = SoftwareBitmap.create_copy_from_buffer(
            writer.detach_buffer(),
            BitmapPixelFormat.BGRA8,
            rgba.width,
            rgba.height,
        )
        res = await engine.recognize_async(sbmp)

        ox, oy = origin
        tokens: list[tuple[float, float, float, float, float, str]] = []
        for line in res.lines:
            words = list(line.words)
            if not words:
                continue
            for w in words:
                w_txt = str(getattr(w, "text", "") or "").strip()
                if not w_txt:
                    continue
                rect = w.bounding_rect
                x_l = ox + float(rect.x)
                x_r = x_l + float(rect.width)
                y_t = oy + float(rect.y)
                y_b = y_t + float(rect.height)
                y_c = (y_t + y_b) * 0.5
                tokens.append((y_c, x_l, x_r, y_t, y_b, w_txt))

        return _merge_tokens_into_lines(tokens, max_chars=max_chars)
    except Exception:
        return None


def run_ocr_on_image_sync(
    img: Image.Image,
    max_chars: int = 1600,
    origin: tuple[int, int] = (0, 0),
) -> str:
    """Synchronous OCR helper (uses fast WinRT OCR when available, else RapidOCR)."""
    text, _ = run_ocr_with_boxes_sync(img, max_chars=max_chars, origin=origin)
    return text


def run_ocr_with_boxes_sync(
    img: Image.Image,
    max_chars: int = 1600,
    origin: tuple[int, int] = (0, 0),
) -> tuple[str, list[tuple[str, int, int]]]:
    """Run OCR and return (text, [(line_text, abs_cx, abs_cy), ...])."""
    if _get_winrt_ocr_engine() is not None:
        try:
            winrt_out = asyncio.run(_run_winrt_ocr_async(img, origin=origin, max_chars=max_chars))
            if winrt_out is not None:
                return winrt_out
        except RuntimeError:
            pass

    scale = 1.0
    work = img
    if work.width > 1280:
        scale = 1280.0 / work.width
        work = work.resize((1280, max(1, int(work.height * scale))), Image.Resampling.BILINEAR)

    arr = np.asarray(work.convert("RGB"))
    engine = _get_rapid_ocr_engine()
    raw_results, _ = engine(arr, use_cls=False)
    if not raw_results:
        return "", []

    ox, oy = origin
    inv = 1.0 / scale
    tokens: list[tuple[float, float, float, float, float, str]] = []
    for entry in raw_results:
        if not isinstance(entry, (list, tuple)) or len(entry) < 3:
            continue
        box, text, score = entry[0], entry[1], entry[2]
        cleaned = str(text or "").strip()
        if not cleaned:
            continue
        try:
            if float(score) < 0.45:
                continue
        except (TypeError, ValueError):
            pass
        xs = [ox + float(pt[0]) * inv for pt in box]
        ys = [oy + float(pt[1]) * inv for pt in box]
        x_l, x_r = min(xs), max(xs)
        y_t, y_b = min(ys), max(ys)
        tokens.append(((y_t + y_b) * 0.5, x_l, x_r, y_t, y_b, cleaned))

    return _merge_tokens_into_lines(tokens, max_chars=max_chars)


_INTERACTIVE_UIA_ROLES: dict[str, str] = {
    "HyperlinkControl": "link",
    "ButtonControl": "button",
    "TabItemControl": "tab",
    "TreeItemControl": "file",
    "ListItemControl": "item",
    "MenuItemControl": "menu",
    "EditControl": "input",
    "CheckBoxControl": "checkbox",
    "ComboBoxControl": "dropdown",
}


def _collect_uia_elements_sync(
    max_elements: int = 40,
    time_budget_s: float = 0.32,
) -> tuple[str, list[tuple[str, str, int, int]]]:
    """Walk the foreground UIA tree (DFS) quickly to extract icons, tabs, files, and links."""
    results: list[tuple[str, str, int, int]] = []
    seen_keys: set[tuple[str, int, int]] = set()
    window_title = ""

    try:
        import uiautomation as auto

        deadline = time.monotonic() + time_budget_s
        with auto.UIAutomationInitializerInThread():
            fg = auto.GetForegroundControl()
            if fg is None:
                return "", []
            window_title = (fg.Name or "").strip()

            stack: list[tuple[Any, int]] = [(fg, 0)]
            while stack and len(results) < max_elements and time.monotonic() < deadline:
                ctrl, depth = stack.pop()
                if depth > 16:
                    continue
                try:
                    ctype = ctrl.ControlTypeName or ""
                    role = _INTERACTIVE_UIA_ROLES.get(ctype)
                    name = (ctrl.Name or "").strip()
                    if role and name and len(name) >= 2 and name.lower() not in _CAPTION_UI_LABELS and not ctrl.IsOffscreen:
                        rect = ctrl.BoundingRectangle
                        if rect and rect.width() >= 8 and rect.height() >= 8:
                            cx = int((rect.left + rect.right) / 2)
                            cy = int((rect.top + rect.bottom) / 2)
                            key = (name.lower()[:40], cx // 16, cy // 16)
                            if key not in seen_keys:
                                seen_keys.add(key)
                                results.append((role, name[:90], cx, cy))
                except Exception:
                    pass

                if depth < 16:
                    try:
                        children = ctrl.GetChildren()
                        for ch in reversed(children[:48]):
                            stack.append((ch, depth + 1))
                    except Exception:
                        pass
    except Exception:
        pass

    return window_title, results


def _encode_image_for_vision(img: Image.Image, max_dim: int = 768) -> str:
    """Resize and JPEG-encode an image as base64 for fast Ollama vision prefill."""
    work = img.convert("RGB")
    if max(work.size) > max_dim:
        work.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    work.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode("ascii")


async def _describe_image_with_ollama_vision(
    img: Image.Image,
    settings: VelanSettings,
    focus_hint: str = "",
) -> str:
    """Use the already-installed Ollama vision-capable model (qwen3.5:4b-q4_K_M) on demand."""
    img_b64 = await asyncio.to_thread(_encode_image_for_vision, img)
    prompt = (
        f"Describe the important visual content shown on this screen focusing on: {focus_hint}. Keep it concise."
        if focus_hint.strip()
        else "Briefly describe what is visible on this screen, including any charts, icons, UI state, or key errors."
    )
    payload = {
        "model": settings.ollama_model,
        "stream": False,
        "think": False,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [img_b64],
            }
        ],
        "options": {
            "num_predict": 110,
            "num_thread": settings.ollama_num_thread,
            "temperature": 0.2,
        },
    }
    url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"
    async with httpx.AsyncClient(timeout=25.0) as client:
        resp = await client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
    return str(((data.get("message") or {}).get("content")) or "").strip()


def _parse_vscode_title(window_title: str) -> tuple[str, str]:
    """Extract (opened_file, workspace_name) from a VS Code window title if present."""
    if not window_title:
        return "", ""
    lower = window_title.lower()
    if "visual studio code" not in lower and not lower.endswith(" - code"):
        return "", ""
    parts = [p.strip() for p in window_title.split(" - ") if p.strip()]
    if len(parts) >= 3:
        return parts[0].lstrip("●• ").strip(), parts[1]
    if len(parts) == 2:
        return parts[0].lstrip("●• ").strip(), ""
    return "", ""


async def extract_screen_content(
    settings: VelanSettings,
    target: Literal["active_window", "full_screen"] = "active_window",
    focus_hint: str = "",
    use_vision: bool = False,
) -> str:
    """Capture screen + inspect UIA controls and WinRT OCR in parallel (~150-300ms)."""
    capture_task = asyncio.to_thread(capture_screen_image_sync, target)
    uia_task = asyncio.to_thread(_collect_uia_elements_sync)
    (img, window_title, effective_target, origin), (uia_title, uia_items) = await asyncio.gather(
        capture_task, uia_task
    )
    if not window_title and uia_title:
        window_title = uia_title

    winrt_out = await _run_winrt_ocr_async(img, origin=origin, max_chars=1400)
    if winrt_out is not None:
        ocr_text, ocr_boxes = winrt_out
    else:
        ocr_text, ocr_boxes = await asyncio.to_thread(run_ocr_with_boxes_sync, img, 1400, origin)

    # Merge UIA semantic items + prioritized non-noise OCR items (sidebar files & tabs first)
    raw_elements: list[ScreenElement] = []
    seen_labels: set[str] = set()

    for role, label, cx, cy in uia_items:
        norm = label.lower()
        if norm in seen_labels or norm in _CAPTION_UI_LABELS:
            continue
        seen_labels.add(norm)
        raw_elements.append(
            ScreenElement(
                element_id=0,
                role=role,
                label=label,
                x=cx,
                y=cy,
                source="uia",
            )
        )

    tab_bottom_y = origin[1] + 115
    sidebar_right_x = origin[0] + int(img.width * 0.28)
    activity_bar_x = origin[0] + 62
    priority_ocr: list[tuple[str, str, int, int]] = []
    regular_ocr: list[tuple[str, str, int, int]] = []

    is_vscode = "visual studio code" in window_title.lower() or window_title.lower().endswith(" - code")

    for line_text, cx, cy in ocr_boxes:
        cleaned = line_text.strip()
        if _is_noise_ocr_label(cleaned) or cleaned.lower() in seen_labels:
            continue
        seen_labels.add(cleaned.lower())

        has_ext = bool(re.search(r"\.\w{1,5}\b", cleaned))
        in_tabs = cy <= tab_bottom_y and cx >= origin[0] + int(img.width * 0.16)
        in_sidebar = cx <= sidebar_right_x and cy > tab_bottom_y
        role = "text"
        if is_vscode and in_tabs:
            role = "tab"
        elif is_vscode and cx <= activity_bar_x:
            role = "icon"
        elif in_sidebar:
            if cleaned.startswith(("v ", "▾ ")) and not has_ext:
                role = "expanded_folder"
            elif cleaned.startswith(("> ", "▸ ")) and not has_ext:
                role = "folder"
            elif has_ext:
                role = "file"
            elif is_vscode and " " not in cleaned and len(cleaned) <= 28:
                role = "folder"
        elif has_ext:
            role = "file"

        if in_tabs or in_sidebar or has_ext:
            priority_ocr.append((role, cleaned[:90], cx, cy))
        else:
            regular_ocr.append((role, cleaned[:90], cx, cy))

    for role, cleaned, cx, cy in [*priority_ocr, *regular_ocr]:
        if len(raw_elements) >= 42:
            break
        raw_elements.append(
            ScreenElement(
                element_id=0,
                role=role,
                label=cleaned,
                x=cx,
                y=cy,
                source="ocr",
            )
        )

    elements = [
        ScreenElement(
            element_id=idx + 1,
            role=el.role,
            label=el.label,
            x=el.x,
            y=el.y,
            source=el.source,
        )
        for idx, el in enumerate(raw_elements[:42])
    ]
    _SCREEN_REGISTRY.update(window_title, elements)

    vision_summary = ""
    if use_vision:
        try:
            vision_summary = await _describe_image_with_ollama_vision(img, settings, focus_hint=focus_hint)
        except Exception as exc:
            vision_summary = f"(Vision analysis unavailable: {exc})"

    parts = [f"Capture: {effective_target} ({img.width}x{img.height})"]
    if window_title:
        parts.append(f"Active Window: {window_title}")

    opened_file, workspace_name = _parse_vscode_title(window_title)
    if opened_file:
        ws_info = f" (Workspace: {workspace_name})" if workspace_name else ""
        parts.append(f"Currently Opened File: {opened_file}{ws_info}")

    shown = elements[:34]
    if shown:
        if is_vscode:
            tabs = [el for el in shown if el.role == "tab"]
            exp_folders = [el for el in shown if el.role == "expanded_folder"]
            folders = [el for el in shown if el.role == "folder"]
            files = [el for el in shown if el.role == "file"]
            icons_btns = [el for el in shown if el.role in {"icon", "button", "menu", "link", "input"}]
            other = [
                el
                for el in shown
                if el.role not in {"tab", "expanded_folder", "folder", "file", "icon", "button", "menu", "link", "input"}
            ]
            if tabs:
                parts.append("Open Tabs: " + ", ".join(f"[{e.element_id}] {e.label}" for e in tabs))
            if exp_folders:
                parts.append("Expanded/Opened Folders: " + ", ".join(f"[{e.element_id}] {e.label}" for e in exp_folders))
            if folders:
                parts.append("Visible Folders: " + ", ".join(f"[{e.element_id}] {e.label}" for e in folders[:12]))
            if files:
                parts.append("Visible Files: " + ", ".join(f"[{e.element_id}] {e.label}" for e in files[:14]))
            if icons_btns:
                parts.append("Icons & Controls: " + ", ".join(f"[{e.element_id}] {e.label}" for e in icons_btns[:10]))
            if other:
                parts.append(
                    "Editor / Terminal / Content:\n"
                    + "\n".join(f"[{e.element_id}] {e.label}" for e in other[:10])
                )
        else:
            lines = [f"[{el.element_id}] {el.role}: {el.label}" for el in shown]
            parts.append("Visible Items (use screen_click with element_id or label):\n" + "\n".join(lines))

    if ocr_text:
        shown_set = {el.label.lower() for el in shown}
        extra_lines = [
            ln
            for ln in ocr_text.splitlines()
            if ln.strip() and not _is_noise_ocr_label(ln) and ln.strip().lower() not in shown_set
        ]
        if extra_lines:
            parts.append("Additional Screen Text:\n" + "\n".join(extra_lines)[:420])
    elif not elements:
        parts.append("Extracted Screen Text: (no readable text detected on screen)")
    if vision_summary:
        parts.append(f"Visual Summary:\n{vision_summary}")
    return "\n".join(parts)


def _click_and_optional_type_sync(
    x: int,
    y: int,
    action: str,
    window_title: str,
    type_text: str,
    press_enter: bool,
) -> str:
    import pyautogui
    import pyperclip

    if window_title:
        try:
            import pygetwindow as gw

            matches = [w for w in gw.getAllWindows() if w.title and window_title[:25].lower() in w.title.lower()]
            if matches and not matches[0].isActive:
                if matches[0].isMinimized:
                    matches[0].restore()
                matches[0].activate()
                time.sleep(0.05)
        except Exception:
            pass

    act = action.lower().strip()
    if act == "double_click":
        pyautogui.doubleClick(x=x, y=y)
    elif act == "right_click":
        pyautogui.rightClick(x=x, y=y)
    else:
        pyautogui.click(x=x, y=y)

    if type_text:
        time.sleep(0.08)
        if type_text.isascii() and "\n" not in type_text and len(type_text) <= 50:
            pyautogui.write(type_text, interval=0.01)
        else:
            try:
                prev = pyperclip.paste()
            except Exception:
                prev = None
            pyperclip.copy(type_text)
            time.sleep(0.03)
            pyautogui.hotkey("ctrl", "v")
            time.sleep(0.05)
            if prev is not None:
                try:
                    pyperclip.copy(prev)
                except Exception:
                    pass
        if press_enter:
            pyautogui.press("enter")

    return f"Performed {act} at ({x}, {y})"


async def click_screen_element(
    settings: VelanSettings,
    element_id: Optional[int] = None,
    label: str = "",
    action: Literal["click", "double_click", "right_click"] = "click",
    type_text: str = "",
    press_enter: bool = False,
) -> str:
    """Locate a visible screen item by element_id or label (refreshing snapshot if needed) and click it."""
    if not _SCREEN_REGISTRY.is_fresh():
        await extract_screen_content(settings, target="active_window")

    target: Optional[ScreenElement] = None
    if element_id is not None:
        target = _SCREEN_REGISTRY.get(int(element_id))
    if target is None and label.strip():
        target = _SCREEN_REGISTRY.find_by_label(label)
        if target is None:
            # Refresh snapshot once in case the user scrolled or switched tabs
            await extract_screen_content(settings, target="active_window")
            target = _SCREEN_REGISTRY.find_by_label(label)

    # Smart VS Code Quick-Open fallback when trying to open a file by name inside VS Code
    active_win = _SCREEN_REGISTRY.window_title.lower()
    if target is None and label.strip() and ("visual studio code" in active_win or " - code" in active_win):
        import pyautogui
        import pyperclip

        quick_query = _clean_screen_target_query(label) or label.strip()
        # In VS Code Quick Open, replace spaces with empty/wildcard so "screen reader" matches "screen_reader.py"
        if " " in quick_query and "." not in quick_query:
            quick_query = quick_query.replace(" ", "")

        await asyncio.to_thread(pyautogui.hotkey, "ctrl", "p")
        await asyncio.sleep(0.15)
        await asyncio.to_thread(pyautogui.write, quick_query, 0.01)
        await asyncio.sleep(0.2)
        await asyncio.to_thread(pyautogui.press, "enter")
        if type_text:
            await asyncio.sleep(0.25)

            def _paste_only() -> None:
                try:
                    prev = pyperclip.paste()
                except Exception:
                    prev = None
                pyperclip.copy(type_text)
                time.sleep(0.03)
                pyautogui.hotkey("ctrl", "v")
                time.sleep(0.05)
                if prev is not None:
                    try:
                        pyperclip.copy(prev)
                    except Exception:
                        pass
                if press_enter:
                    pyautogui.press("enter")

            await asyncio.to_thread(_paste_only)
        return f"Opened '{quick_query}' in VS Code via Quick Open."

    if target is None:
        return (
            f"Could not find screen item matching "
            f"{f'id={element_id}' if element_id is not None else repr(label)}. "
            "Call read_screen first to see the visible items."
        )

    msg = await asyncio.to_thread(
        _click_and_optional_type_sync,
        target.x,
        target.y,
        action,
        _SCREEN_REGISTRY.window_title,
        type_text,
        press_enter,
    )
    suffix = f" and typed text" if type_text else ""
    return f"{msg} on '{target.label}'{suffix}."


def build_screen_reader_tools(settings: VelanSettings) -> list[BaseTool]:
    """Create fast screen reading and screen click tools."""

    @tool
    async def read_screen(
        target: Literal["active_window", "full_screen"] = "active_window",
        focus_hint: str = "",
        use_vision: bool = False,
    ) -> str:
        """Capture and read content + clickable items currently visible on screen (YouTube videos, VS Code files, errors, pages).

        Args:
            target: 'active_window' (default, faster and cleaner) or 'full_screen'.
            focus_hint: Optional topic or question about what to look for on the screen.
            use_vision: Set True ONLY for non-text visuals like charts, diagrams, or icons.
        """
        try:
            return await extract_screen_content(
                settings,
                target=target,
                focus_hint=focus_hint,
                use_vision=use_vision,
            )
        except Exception as exc:
            return f"Failed to read screen: {exc}"

    @tool
    async def screen_click(
        element_id: Optional[int] = None,
        label: str = "",
        action: Literal["click", "double_click", "right_click"] = "click",
        type_text: str = "",
        press_enter: bool = False,
    ) -> str:
        """Click, double-click, or right-click a visible item on screen by its [id] or text label from read_screen, and optionally type text.

        Args:
            element_id: Numeric [id] returned by read_screen.
            label: Visible text/filename/video title to match if element_id is omitted.
            action: 'click' (default), 'double_click' (e.g. opening files), or 'right_click'.
            type_text: Optional text to type/paste immediately after clicking.
            press_enter: Whether to press Enter after typing.
        """
        try:
            return await click_screen_element(
                settings,
                element_id=element_id,
                label=label,
                action=action,
                type_text=type_text,
                press_enter=press_enter,
            )
        except Exception as exc:
            return f"Failed to click screen item: {exc}"

    return [read_screen, screen_click]
