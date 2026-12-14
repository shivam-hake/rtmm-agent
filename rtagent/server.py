"""FastAPI application: WebSocket transport, static web client, health and metrics.

Run:  python -m rtagent            (or: uvicorn rtagent.server:app)
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from . import protocol
from .config import ROOT, Settings
from .memory import ConversationMemory
from .session import Engines, Session
from .transport.egress import Egress

log = logging.getLogger("rtagent")
WEB = ROOT / "web"


def enable_hi_res_timer() -> None:
    """Windows' default 15.6 ms timer makes asyncio.sleep() coarse; ask for 1 ms."""
    if sys.platform == "win32":
        with contextlib.suppress(Exception):
            import ctypes
            ctypes.windll.winmm.timeBeginPeriod(1)


class SessionRegistry:
    """Keeps conversation memory of disconnected sessions so clients can resume."""

    def __init__(self, ttl_s: float):
        self.ttl = ttl_s
        self.parked: dict[str, tuple[float, ConversationMemory]] = {}

    def take(self, sid: str | None, max_turns: int) -> tuple[str, ConversationMemory, bool]:
        now = time.monotonic()
        self.parked = {k: v for k, v in self.parked.items() if now - v[0] < self.ttl}
        if sid and sid in self.parked:
            return sid, self.parked.pop(sid)[1], True
        return sid or uuid.uuid4().hex[:12], ConversationMemory(max_turns), False

    def park(self, sid: str, mem: ConversationMemory) -> None:
        self.parked[sid] = (time.monotonic(), mem)


def create_app(settings: Settings | None = None, engines: Engines | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    state: dict = {"engines": engines}
    registry = SessionRegistry(settings.session_resume_s)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        enable_hi_res_timer()
        logging.basicConfig(level=settings.log_level,
                            format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        if state["engines"] is None:
            state["engines"] = await asyncio.to_thread(Engines.load, settings)
        eng: Engines = state["engines"]
        await eng.vlm.warmup()
        if eng.answer_llm is not None:
            await eng.answer_llm.warmup()
        # warm the TTS graph so the first user turn doesn't pay ONNX initialisation
        await asyncio.get_running_loop().run_in_executor(eng.tts_exec, eng.tts.synth, "Hello.")
        log.info("engines ready: %s", eng.describe())
        yield

    app = FastAPI(title="Real-time multimodal voice agent", lifespan=lifespan)
    if WEB.exists():
        app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.get("/")
    async def index():
        return FileResponse(WEB / "index.html")

    @app.get("/healthz")
    async def healthz():
        eng = state["engines"]
        return {"ok": eng is not None, "engines": eng.describe() if eng else None}

    @app.get("/stats")
    async def stats():
        return JSONResponse(state["engines"].telemetry.summary())

    @app.get("/metrics")
    async def metrics():
        return PlainTextResponse(state["engines"].telemetry.prometheus())

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        await ws.accept()
        eng: Engines = state["engines"]
        try:
            hello = json.loads(await asyncio.wait_for(ws.receive_text(), 10))
        except Exception:
            await ws.close(code=1002)
            return
        if hello.get("type") != "hello" or int(hello.get("sample_rate", 16000)) != settings.sample_rate:
            await ws.send_text(json.dumps({"type": "error", "message": "expected hello @16 kHz PCM16"}))
            await ws.close(code=1002)
            return
        sid, memory, resumed = registry.take(hello.get("session_id"), settings.max_history_turns)
        egress = Egress(ws.send_text, ws.send_bytes, settings.max_audio_lead_ms, settings.tts_frame_ms)
        session = Session(settings, eng, egress, sid, memory)
        egress.send_json({"type": "hello_ack", "session_id": sid, "resumed": resumed,
                          "server_ms": time.time() * 1000, **eng.describe(),
                          "config": {"endpoint_ms": settings.vad_endpoint_silence_ms,
                                     "provisional_ms": settings.vad_provisional_silence_ms,
                                     "speculative": settings.speculative,
                                     "max_frames": settings.vision_max_frames_per_turn,
                                     "token_budget": settings.vision_token_budget}})
        egress.send_json({"type": "ping", "t": time.time() * 1000})
        writer = asyncio.create_task(egress.run(), name="egress")
        bad = 0
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if (data := msg.get("bytes")) is not None:
                    try:
                        kind, seq, ts, payload = protocol.unpack_in(data)
                    except ValueError:
                        bad += 1
                        if bad > 100:
                            break
                        continue
                    if kind == protocol.AUDIO_IN:
                        session.on_audio(seq, ts, payload)
                    else:
                        session.on_video(seq, ts, payload)
                elif (text := msg.get("text")) is not None:
                    try:
                        session.on_json(json.loads(text))
                    except (ValueError, KeyError, TypeError):
                        bad += 1
                if writer.done():   # socket write failed -> connection is gone
                    break
        except WebSocketDisconnect:
            pass
        finally:
            egress.closed = True
            writer.cancel()
            await session.close()
            registry.park(sid, memory)
            eng.telemetry.record("session_end", {"session": sid, **session.stats,
                                                 "vision": session.vision.stats})

    return app


app = create_app()
