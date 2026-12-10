"""FastAPI + WebSocket local server backing Velan's J.A.R.V.I.S. desktop HUD."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any, Callable, Optional

import psutil
import uvicorn
from fastapi import Body, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from velan.ui.events import UIEventBus

if TYPE_CHECKING:
    from velan.memory.sqlite_store import SQLiteMemoryStore

STATIC_DIR = Path(__file__).resolve().parent / "static"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"


def _read_telemetry() -> dict[str, Any]:
    """Read lightweight local CPU, RAM, disk drives, uptime, and battery telemetry."""
    cpu = round(float(psutil.cpu_percent(interval=None)), 1)
    mem = psutil.virtual_memory()
    bat = psutil.sensors_battery()
    bat_pct: Optional[int] = None
    bat_plugged: Optional[bool] = None
    if bat is not None:
        bat_pct = int(round(float(bat.percent)))
        bat_plugged = bool(bat.power_plugged)

    disks: list[dict[str, Any]] = []
    try:
        for part in psutil.disk_partitions(all=False):
            if "cdrom" in (part.opts or "").lower():
                continue
            try:
                usage = psutil.disk_usage(part.mountpoint)
                disks.append(
                    {
                        "drive": part.device.rstrip("\\/"),
                        "total_gb": round(usage.total / (1024**3)),
                        "free_gb": round(usage.free / (1024**3)),
                        "pct": round(float(usage.percent), 1),
                    }
                )
            except OSError:
                continue
            if len(disks) >= 4:
                break
    except Exception:
        pass

    try:
        uptime_s = max(0, int(time.time() - psutil.boot_time()))
    except Exception:
        uptime_s = 0

    return {
        "cpu_pct": cpu,
        "ram_pct": round(float(mem.percent), 1),
        "ram_used_gb": round(mem.used / (1024**3), 1),
        "ram_total_gb": round(mem.total / (1024**3), 1),
        "battery_pct": bat_pct,
        "battery_plugged": bat_plugged,
        "disks": disks,
        "uptime_s": uptime_s,
    }


def create_hud_app(
    bus: UIEventBus,
    on_activate: Optional[Callable[[], None]] = None,
    sqlite_store: Optional["SQLiteMemoryStore"] = None,
    _store_ref: Optional[list[Optional["SQLiteMemoryStore"]]] = None,
) -> FastAPI:
    """Build the FastAPI application serving the static HUD and WebSocket stream."""
    app = FastAPI(title="Velan Desktop HUD", docs_url=None, redoc_url=None)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    store_holder = _store_ref if _store_ref is not None else [sqlite_store]
    mem_events: list[dict[str, Any]] = []
    mem_seq = 0

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(str(STATIC_DIR / "index.html"))

    @app.get("/favicon.ico")
    async def favicon() -> FileResponse:
        ico = ASSETS_DIR / "velan.ico"
        if not ico.exists():
            raise HTTPException(status_code=404, detail="Icon not found")
        return FileResponse(str(ico), media_type="image/x-icon", headers={"Cache-Control": "no-store"})

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        tele = await asyncio.to_thread(_read_telemetry)
        return {
            "ok": True,
            "app": "velan-hud",
            "state": bus.get_snapshot()["state"],
            "telemetry": tele,
        }

    @app.post("/api/activate")
    async def activate() -> dict[str, Any]:
        if on_activate is not None:
            on_activate()
        return {"ok": True, "app": "velan-hud"}

    @app.get("/api/calendar")
    async def list_calendar(month: str = "") -> dict[str, Any]:
        store = store_holder[0]
        if store is not None:
            events = await store.list_calendar_events(month_prefix=month)
        else:
            events = [
                e for e in mem_events if not month or str(e.get("event_date", "")).startswith(month)
            ]
        return {"ok": True, "events": events}

    @app.post("/api/calendar")
    async def create_or_update_calendar(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        nonlocal mem_seq
        event_date = str(payload.get("event_date", "")).strip()
        title = str(payload.get("title", "")).strip()
        event_time = str(payload.get("event_time", "")).strip()
        notes = str(payload.get("notes", "")).strip()
        raw_id = payload.get("id")
        event_id = int(raw_id) if raw_id is not None and str(raw_id).strip() else None
        if not event_date or not title:
            raise HTTPException(status_code=400, detail="event_date and title are required")

        store = store_holder[0]
        if store is not None:
            saved = await store.upsert_calendar_event(
                event_date=event_date,
                title=title,
                event_time=event_time,
                notes=notes,
                event_id=event_id,
            )
        else:
            if event_id is not None:
                for item in mem_events:
                    if item["id"] == event_id:
                        item.update(
                            {
                                "event_date": event_date,
                                "title": title,
                                "event_time": event_time,
                                "notes": notes,
                            }
                        )
                        saved = dict(item)
                        break
                else:
                    raise HTTPException(status_code=404, detail="Event not found")
            else:
                mem_seq += 1
                saved = {
                    "id": mem_seq,
                    "event_date": event_date,
                    "title": title,
                    "event_time": event_time,
                    "notes": notes,
                }
                mem_events.append(saved)
        bus.publish("calendar_updated", event_date=event_date)
        return {"ok": True, "event": saved}

    @app.put("/api/calendar/{event_id}")
    async def update_calendar(event_id: int, payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
        merged = dict(payload)
        merged["id"] = event_id
        return await create_or_update_calendar(merged)

    @app.delete("/api/calendar/{event_id}")
    async def delete_calendar(event_id: int) -> dict[str, Any]:
        store = store_holder[0]
        if store is not None:
            deleted = await store.delete_calendar_event(event_id)
        else:
            before = len(mem_events)
            mem_events[:] = [e for e in mem_events if e["id"] != event_id]
            deleted = len(mem_events) < before
        bus.publish("calendar_updated")
        return {"ok": True, "deleted": deleted}

    @app.websocket("/ws")
    async def ws_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()
        queue = bus.subscribe()
        await websocket.send_json(bus.get_snapshot())
        tele = await asyncio.to_thread(_read_telemetry)
        await websocket.send_json({"type": "telemetry", **tele})

        async def _sender() -> None:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=3.0)
                    await websocket.send_json(event)
                except asyncio.TimeoutError:
                    t = await asyncio.to_thread(_read_telemetry)
                    await websocket.send_json({"type": "telemetry", **t})

        async def _receiver() -> None:
            while True:
                raw = await websocket.receive_text()
                try:
                    payload = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict):
                    bus.dispatch_command(payload)

        sender_task = asyncio.create_task(_sender())
        receiver_task = asyncio.create_task(_receiver())
        try:
            _, pending = await asyncio.wait(
                {sender_task, receiver_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
                try:
                    await task
                except BaseException:
                    pass
        except (WebSocketDisconnect, asyncio.CancelledError):
            pass
        finally:
            bus.unsubscribe(queue)

    return app


class HUDServer:
    """Manages an in-process uvicorn HTTP/WebSocket server on the active asyncio loop."""

    def __init__(
        self,
        bus: UIEventBus,
        host: str = "127.0.0.1",
        port: int = 8765,
        on_activate: Optional[Callable[[], None]] = None,
        sqlite_store: Optional["SQLiteMemoryStore"] = None,
    ) -> None:
        self.bus = bus
        self.host = host
        self.port = int(port)
        self._store_ref: list[Optional["SQLiteMemoryStore"]] = [sqlite_store]
        self.app = create_hud_app(
            bus,
            on_activate=on_activate,
            sqlite_store=sqlite_store,
            _store_ref=self._store_ref,
        )
        self._server: Optional[uvicorn.Server] = None
        self._task: Optional[asyncio.Task[Any]] = None

    def set_sqlite_store(self, sqlite_store: Optional["SQLiteMemoryStore"]) -> None:
        """Attach an initialized SQLiteMemoryStore once backend boot finishes."""
        self._store_ref[0] = sqlite_store

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    async def start(self) -> None:
        """Start the uvicorn server cleanly without signal-handler interference."""
        config = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
            log_level="warning",
            access_log=False,
        )
        self._server = uvicorn.Server(config)
        self._server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self._task = asyncio.create_task(self._server.serve())
        while not self._server.started and not self._task.done():
            await asyncio.sleep(0.02)

    async def stop(self) -> None:
        """Stop the local HUD server cleanly."""
        if self._server is not None:
            self._server.should_exit = True
        if self._task is not None and not self._task.done():
            try:
                await asyncio.wait_for(self._task, timeout=3.0)
            except (asyncio.TimeoutError, BaseException):
                self._task.cancel()
