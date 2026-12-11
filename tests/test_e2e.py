"""End-to-end over a real WebSocket with model-free engines (energy VAD, oracle ASR,
formant TTS, grounded VLM): turn-taking, visual grounding, TTFAB and barge-in."""
import asyncio
import socket
import threading
import time

import numpy as np
import pytest
import uvicorn

from rtagent.config import Settings
from rtagent.server import create_app
from rtagent.session import Engines
from rtagent.tts import SynthTTS
from bench.client import BenchClient
from bench.scenarios import Director, grade


class FakeVoice:
    def __init__(self):
        self.tts = SynthTTS(ms_per_char=55)

    def say(self, text):
        return self.tts.synth(text).astype(np.float32)


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    s = Settings(vad_backend="energy", asr="oracle", tts="synth", vlm="grounded",
                 models_dir=str(tmp_path_factory.mktemp("models")), runs_dir=str(tmp_path_factory.mktemp("runs")),
                 log_level="WARNING")
    app = create_app(s, Engines.load(s))
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, ws="websockets", log_level="warning"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    yield f"ws://127.0.0.1:{port}/ws"
    srv.should_exit = True
    th.join(5)


async def _ask(c, d, voice, q):
    u = await c.say(voice.say(q), hint=q)
    ev = await c.wait_for(lambda t, m: m.get("type") == "response_start" and t >= u.start_wall, 5)
    assert ev is not None, "no response"
    gen = ev[1]["gen"]
    for _ in range(500):
        if gen in c.first_audio:
            break
        await asyncio.sleep(0.01)
    return u, gen


def test_turn_grounding_ttfab_and_memory(server):
    async def go():
        voice = FakeVoice()
        async with BenchClient(server, fps=5) as c:
            d = Director(1)
            c.video_source = d.frame
            await asyncio.sleep(1.5)
            u, gen = await _ask(c, d, voice, "What color is the shape?")
            ttfab = c.first_audio[gen] - u.end_wall
            await c.wait_for(lambda t, m: m.get("type") == "response_end" and m["gen"] == gen, 10)
            assert grade(c.response_text(gen), [o.color for o in d.now])
            assert ttfab < 600, ttfab
            await c.wait_playback_end(gen)
            await asyncio.sleep(0.3)
            u, gen2 = await _ask(c, d, voice, "What did I ask you before?")
            await c.wait_for(lambda t, m: m.get("type") == "response_end" and m["gen"] == gen2, 10)
            assert "color" in c.response_text(gen2).lower()
    asyncio.run(go())


def test_bargein_cancels_fast_and_drops_stale_audio(server):
    async def go():
        voice = FakeVoice()
        async with BenchClient(server, fps=5) as c:
            d = Director(2)
            c.video_source = d.frame
            await asyncio.sleep(1.0)
            _, gen = await _ask(c, d, voice, "Describe everything in detail, please.")
            await asyncio.sleep(0.8)
            task = asyncio.create_task(c.say(voice.say("Wait, how many shapes are there?"), hint="Wait, how many shapes are there?"))
            while c.utt is None or c.utt.start_wall is None:
                await asyncio.sleep(0.001)
            onset = c.utt.start_wall
            ev = await c.wait_for(lambda t, m: m.get("type") == "cancel" and m["gen"] == gen, 2)
            await task
            assert ev is not None
            assert ev[0] - onset < 250            # energy VAD + CI jitter; Silero target is <150
            assert c.player.buffered == 0
            ev2 = await c.wait_for(lambda t, m: m.get("type") == "response_end" and m["gen"] > gen, 10)
            assert ev2 is not None and "shape" in ev2[1]["text"]
    asyncio.run(go())
