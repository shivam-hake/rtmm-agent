"""Fast, model-free unit tests for every pipeline stage."""
import asyncio
import json

import numpy as np
import pytest

from rtagent import protocol
from rtagent.audio.vad import EnergyVAD, VADParams, VADStateMachine
from rtagent.asr import looks_incomplete
from rtagent.memory import ConversationMemory
from rtagent.pipeline.chunker import SpeechChunker
from rtagent.transport.egress import Egress
from rtagent.tts import SynthTTS
from rtagent.vision.features import extract, novelty
from rtagent.vision.keyframes import KeyframeSelector, VisualBuffer


# ---------------------------------------------------------------- protocol
def test_protocol_roundtrip():
    pcm = np.arange(320, dtype="<i2").tobytes()
    kind, seq, ts, payload = protocol.unpack_in(protocol.pack_audio_in(7, 123.5, pcm))
    assert (kind, seq, ts, bytes(payload)) == (protocol.AUDIO_IN, 7, 123.5, pcm)
    gen, seq, sr, payload = protocol.unpack_audio_out(protocol.pack_audio_out(3, 9, 16000, pcm))
    assert (gen, seq, sr, bytes(payload)) == (3, 9, 16000, pcm)
    with pytest.raises(ValueError):
        protocol.unpack_in(b"\x09" + b"\x00" * 20)


# ---------------------------------------------------------------- VAD state machine
def run_sm(probs, **kw):
    sm = VADStateMachine(VADParams(**kw))
    out = []
    for i, p in enumerate(probs):
        out += [(k, s // 512, i) for k, s in sm.process(p, i * 512)]
    return out


def test_vad_start_requires_min_speech():
    assert run_sm([1, 1, 0, 0] + [0] * 10) == []                     # 64 ms blip: ignored
    ev = run_sm([0, 1, 1, 1, 1] + [0] * 10)
    assert ev[0] == ("start", 1, 3)                                    # onset marked at frame 1


def test_vad_pause_end_and_resume():
    ev = run_sm([1] * 5 + [0] * 3 + [1] * 3 + [0] * 10)
    kinds = [e[0] for e in ev]
    assert kinds == ["start", "pause", "resume", "pause", "end"]
    end = [e for e in ev if e[0] == "end"][0]
    assert end[1] == 11 and end[2] == 11 + 8 - 1                     # 256 ms = 8 frames of silence


def test_vad_hysteresis_band_does_not_end():
    ev = run_sm([1] * 5 + [0.4] * 20)                                  # between neg (0.35) and pos (0.5)
    assert [e[0] for e in ev] == ["start"]


def test_energy_vad_separates_voice_from_white_noise():
    vad = EnergyVAD()
    rng = np.random.default_rng(0)
    for _ in range(30):
        vad(rng.normal(0, 0.003, 512).astype(np.float32))
    noise_p = np.mean([vad(rng.normal(0, 0.05, 512).astype(np.float32)) for _ in range(20)])
    v = SynthTTS().synth("hello there how are you").astype(np.float32) / 32768
    voice_p = np.mean([vad(v[i:i + 512]) for i in range(0, len(v) - 512, 512)])
    assert voice_p > 0.6 and noise_p < 0.2


def test_semantic_endpointing_signal():
    assert looks_incomplete("show me the")
    assert not looks_incomplete("what color is it?")


# ---------------------------------------------------------------- chunker
def feed(chunker, text):
    out = []
    for tok in text.split(" "):
        out += chunker.push(tok + " ")
    return out + chunker.flush()


def test_first_chunk_is_short_and_eager():
    c = SpeechChunker()
    chunks = feed(c, "I see an orange square and a purple circle on the table today.")
    assert len(chunks[0].split()) <= 3
    assert " ".join(chunks).replace("  ", " ") .startswith("I see an orange")


def test_chunker_respects_sentences_numbers_and_abbreviations():
    c = SpeechChunker()
    chunks = feed(c, "It's purple. The price is 3.5 dollars, e.g. cheap. Dr. Smith agrees with this plan entirely.")
    assert chunks[0] == "It's purple."
    joined = " | ".join(chunks)
    assert "3.5" in joined and "e.g. cheap" in joined and "Dr. Smith" in joined


def test_chunker_strips_markdown():
    c = SpeechChunker()
    assert "**" not in " ".join(feed(c, "**Bold** text with `code` here, and more words follow now."))


# ---------------------------------------------------------------- vision
def _jpeg(color=(200, 40, 40), pos=200, noise=0, seed=0):
    import io
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(seed)
    im = Image.new("RGB", (640, 480), (170, 170, 170))
    ImageDraw.Draw(im).ellipse([pos, 180, pos + 120, 300], fill=color)
    a = np.asarray(im, dtype=np.float32) + rng.normal(0, noise, (480, 640, 3))
    out = io.BytesIO()
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(out, "JPEG", quality=75)
    return out.getvalue()


def test_novelty_ignores_noise_and_flicker_but_sees_change():
    a, b = extract(_jpeg(noise=4, seed=1)), extract(_jpeg(noise=4, seed=2))
    assert novelty(a, b) < 0.3
    import io
    from PIL import Image, ImageEnhance
    bright = io.BytesIO()
    ImageEnhance.Brightness(Image.open(io.BytesIO(_jpeg()))).enhance(1.06).save(bright, "JPEG")
    assert novelty(extract(_jpeg()), extract(bright.getvalue())) < 0.3   # 6 % exposure change
    assert novelty(a, extract(_jpeg(color=(40, 160, 60)))) > 1.0          # recoloured object
    assert novelty(a, extract(_jpeg(pos=420))) > 1.0                       # moved object


def test_keyframe_selector_commits_once_per_view():
    ks = KeyframeSelector()
    frames = [_jpeg(seed=i, noise=3) for i in range(10)] + \
             [_jpeg(color=(40, 80, 220), seed=i, noise=3) for i in range(10)]
    commits = [ks.process(j, i * 200.0) for i, j in enumerate(frames)]
    kept = [c for c in commits if c is not None]
    assert len(kept) == 2 and kept[1].reason == "change"


def test_visual_buffer_selection_budget_and_order():
    vb = VisualBuffer(size=8, long_side=512)
    ks = KeyframeSelector(settle_ms=0, min_interval_ms=0)
    colors = [(200, 40, 40), (40, 160, 60), (40, 80, 220), (240, 210, 45)]
    for i, col in enumerate(colors):
        j = _jpeg(color=col)
        c = ks.process(j, i * 1000.0)
        vb.add(vb.make_keyframe(c))
        vb.note_frame(j, i * 1000.0, c.feats)
    sel = vb.select(2000, 3000, max_frames=3, token_budget=600)
    assert sel.tokens <= 600 and 1 <= len(sel.frames) <= 3
    assert [f.capture_ms for f in sel.frames] == sorted(f.capture_ms for f in sel.frames)
    assert sel.frames[-1].capture_ms == 3000.0                             # current view last
    assert sel.naive_tokens > sel.tokens


# ---------------------------------------------------------------- memory
def test_memory_keeps_images_only_on_current_turn():
    m = ConversationMemory(max_turns=2)
    for i in range(4):
        m.add_user(f"q{i}", 2)
        m.add_assistant(f"a{i}")
    from rtagent.vision.keyframes import Selection
    msgs = m.build("now?", Selection(), 0)
    assert msgs[0]["role"] == "user" and len(msgs) == 5
    assert all(b["type"] == "text" for msg in msgs[:-1] for b in msg["content"])


# ---------------------------------------------------------------- egress
def test_egress_cancel_purges_and_prioritises():
    async def go():
        sent = []

        async def st(t):
            sent.append(("t", json.loads(t)))

        async def sb(b):
            sent.append(("b", protocol.unpack_audio_out(b)[0]))
            await asyncio.sleep(0)

        e = Egress(st, sb, max_lead_ms=10_000, frame_ms=40)
        e.send_audio(1, 16000, np.zeros(16000, np.int16))     # 25 frames queued
        e.drop(1)
        e.send_json({"type": "cancel", "gen": 1}, priority=True)
        e.send_audio(1, 16000, np.zeros(1600, np.int16))      # late audio of a cancelled gen
        e.send_audio(2, 16000, np.zeros(1600, np.int16))
        task = asyncio.create_task(e.run())
        await asyncio.sleep(0.05)
        task.cancel()
        return sent
    sent = asyncio.run(go())
    assert sent[0] == ("t", {"type": "cancel", "gen": 1})
    assert all(g == 2 for k, g in sent if k == "b")


def test_egress_lead_limiter_paces_audio():
    async def go():
        n = 0

        async def st(t):
            pass

        async def sb(b):
            nonlocal n
            n += 1
        e = Egress(st, sb, max_lead_ms=200, frame_ms=40)
        e.send_audio(1, 16000, np.zeros(16000 * 3, np.int16))   # 3 s of audio
        task = asyncio.create_task(e.run())
        await asyncio.sleep(0.3)
        task.cancel()
        return n
    n = asyncio.run(go())
    assert 5 <= n <= 20          # ~ (200 ms lead + 300 ms elapsed) / 40 ms, not all 75 frames


def test_residual_echo_gate_blocks_echo_but_not_user():
    """While the agent talks, its own voice leaking into the mic must not trigger barge-in."""
    from concurrent.futures import ThreadPoolExecutor
    from rtagent.audio.perception import AudioPerception
    from rtagent.config import Settings
    from rtagent.events import EventBus, SpeechStart

    class AlwaysSpeech:                 # worst case: the VAD calls everything speech
        def __call__(self, frame):
            return 0.95

    class NoASR:
        def new_stream(self):
            class S:
                def accept(self, x): pass
                def partial(self): return ""
                def flush(self): return ""
                def finalize(self): return ""
                def invalidate(self): pass
            return S()

    async def run(level_db: float) -> bool:
        bus = EventBus()
        q = bus.subscribe(SpeechStart)
        ap = AudioPerception(Settings(), AlwaysSpeech(), NoASR(), bus, ThreadPoolExecutor(1))
        rng = np.random.default_rng(0)
        agent = (rng.standard_normal(16000) * 32768 * 10 ** (-17 / 20)).astype(np.int16)
        ap.note_reference(agent)                        # agent voice at about -17 dBFS
        ap.set_bargein_mode(True)
        mic = rng.standard_normal(16000 // 2) * 32768 * 10 ** (level_db / 20)
        ap.push(mic.astype("<i2").tobytes(), 0.0)
        await asyncio.sleep(0.01)
        ap.close()
        return not q.empty()

    assert asyncio.run(run(-47.0)) is False             # echo 30 dB below the agent: gated
    assert asyncio.run(run(-26.0)) is True              # user speaking normally: barge-in


def test_openai_compatible_vlm_streams_and_sends_images(monkeypatch):
    """Groq/OpenAI-compatible backend: images become data URLs, SSE deltas stream out in order."""
    import httpx
    from rtagent.config import Settings
    from rtagent.llm.providers import OpenAICompatVLM

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["auth"] = req.headers["authorization"]
        seen["body"] = json.loads(req.content)
        sse = "".join(f'data: {json.dumps({"choices": [{"delta": {"content": t}}]})}\n\n'
                      for t in ["I see ", "a red ", "circle."]) + "data: [DONE]\n\n"
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    vlm = OpenAICompatVLM(Settings(vlm="groq"))
    vlm.http = httpx.AsyncClient(base_url="https://api.groq.com/openai/v1",
                                 transport=httpx.MockTransport(handler),
                                 headers={"Authorization": "Bearer test-key"})
    msgs = [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUJD"}},
        {"type": "text", "text": "What do you see?"}]}]

    async def run():
        return [t async for t in vlm.stream("sys", msgs)]

    assert "".join(asyncio.run(run())) == "I see a red circle."
    user = seen["body"]["messages"][1]["content"]
    assert user[0] == {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}}
    assert seen["body"]["stream"] is True and seen["auth"] == "Bearer test-key"


def test_openai_compatible_vlm_speaks_on_long_rate_limit(monkeypatch):
    """A 429 with a long wait must become a spoken sentence, not a raw error."""
    import httpx
    from rtagent.config import Settings
    from rtagent.llm.providers import OpenAICompatVLM

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(429, text='{"error":{"message":"Please try again in 7.39s."}}')

    vlm = OpenAICompatVLM(Settings(vlm="groq"))
    vlm.http = httpx.AsyncClient(base_url="https://x", transport=httpx.MockTransport(handler))

    async def run():
        return "".join([t async for t in vlm.stream("sys", [{"role": "user", "content": "hi"}])])

    out = asyncio.run(run())
    assert "rate limited" in out and "7 seconds" in out and len(calls) == 1
    assert OpenAICompatVLM.retry_after({}, "try again in 450ms") == 0.45


def test_needs_vision_is_conservative():
    """Only clearly conversational turns drop camera frames; every visual question keeps them."""
    from bench.scenarios import QUESTIONS
    from rtagent.llm.intent import needs_vision

    for kind, q in QUESTIONS.items():
        assert needs_vision(q) == (kind != "memory"), (kind, q)
    visual = ["What is it?", "What colour is it?", "Describe everything in detail.",
              "What did you see before this?", "What am I holding?", "Is it bigger than before?",
              "Wait, how many shapes are there?", "Say that again", "Can you read this?", ""]
    for q in visual:
        assert needs_vision(q), q
    for q in ["What did I ask you before?", "What was my last question?", "Thanks!",
              "What did you just say?", "How are you?", "hello"]:
        assert not needs_vision(q), q


def test_partial_after_pause_is_not_stale():
    """After a provisional pause, partials must return the full pause transcript, not an older
    throttled partial (a stale "what colour is the" would wrongly extend the endpoint)."""
    from rtagent.asr import SegmentStream, looks_incomplete

    class Fake:
        sr = 16000
        def transcribe(self, x):
            return "What colour is the" if len(x) < 16000 * 1.5 else "What colour is the shape?"

    st = SegmentStream(Fake())
    st.accept(np.zeros(16000 * 1, np.float32))
    assert looks_incomplete(st.partial())                      # mid-sentence partial
    st.accept(np.zeros(int(16000 * 0.8), np.float32))
    assert st.flush() == "What colour is the shape?"           # provisional pause
    st.accept(np.zeros(1600, np.float32))
    assert not looks_incomplete(st.partial())                  # no stale partial afterwards


# ----------------------------------------------------------------- caption-ahead answering
def _scene_jpeg(seed: int) -> bytes:
    import random
    from bench.media import SceneSpec, VideoScript, random_objects, render
    rng = random.Random(seed)
    return render(VideoScript([SceneSpec(0.0, 1e9, random_objects(rng))], seed=seed), 0.5)


def _keyframe(buf, jpeg: bytes, ms: float):
    from rtagent.vision.keyframes import Commit
    return buf.make_keyframe(Commit(jpeg, ms, extract(jpeg), 1.0, "scene"), with_thumb=False)


def test_describer_describes_reuses_and_waits():
    from rtagent.config import Settings
    from rtagent.llm.providers import GroundedVLM
    from rtagent.vision.describer import SceneDescriber

    async def go():
        s = Settings(grounded_ttft_ms=120, grounded_token_ms=0)
        d = SceneDescriber(s, GroundedVLM(s))
        buf = VisualBuffer()
        a, a_again, b = (_keyframe(buf, _scene_jpeg(1), 0), _keyframe(buf, _scene_jpeg(1), 500),
                         _keyframe(buf, _scene_jpeg(2), 1000))
        d.on_keyframe(a)
        d.on_keyframe(a_again)                      # same view while `a` is in flight: no 2nd request
        assert not a.caption
        assert await d.ensure([a, a_again], 1000)   # waits for the in-flight description
        assert a.caption and a.caption == a_again.caption and "background" in a.caption
        d.on_keyframe(b)
        assert not await d.ensure([b], 10)          # not ready within 10 ms -> caller falls back
        assert await d.ensure([b], 1000) and b.caption_of == b.id   # described on its own
        live = _keyframe(buf, _scene_jpeg(3), 2000)  # never queued (e.g. the live frame) ...
        assert await d.ensure([live], 1000)          # ... is described on demand, not sent to the VLM twice
        assert live.caption and d.stats["on_demand"] == 1
        assert d.stats["described"] + d.stats["reused"] == 4   # every view described once or reused
        d.close()

    asyncio.run(go())


def test_text_route_answers_from_descriptions():
    """The fast text model sees descriptions, not pixels, and must still answer correctly."""
    from rtagent.config import Settings
    from rtagent.llm import scene
    from rtagent.llm.providers import TEXT_SYSTEM_PROMPT, GroundedVLM
    from rtagent.vision.keyframes import Selection

    s = Settings(grounded_token_ms=0)
    buf = VisualBuffer()
    before, now = _keyframe(buf, _scene_jpeg(4), 0), _keyframe(buf, _scene_jpeg(5), 3000)
    for kf in (before, now):
        kf.caption = GroundedVLM.caption_text(scene.analyze(kf.model_jpeg))
    sel = Selection(frames=[before, now])
    mem = ConversationMemory()
    msgs = mem.build_text("What did you see before this?", sel, 3500)
    flat = " ".join(b["text"] for b in msgs[-1]["content"])
    assert "image" not in {b["type"] for b in msgs[-1]["content"]}
    assert "Camera (current view):" in flat and "before you finished speaking" in flat
    llm = GroundedVLM(s, ttft_ms=0)
    before_desc = scene.describe(scene.analyze(before.model_jpeg))
    assert llm.compose(msgs) == f"Before this, you showed me {before_desc}."
    now_desc = scene.describe(scene.analyze(now.model_jpeg))
    assert now_desc in llm.compose(mem.build_text("What do you see right now?", sel, 3500))
    assert "descriptions" in TEXT_SYSTEM_PROMPT and "first person" in TEXT_SYSTEM_PROMPT


def test_past_reference_and_history_cap():
    from rtagent.llm.intent import refers_to_past
    assert refers_to_past("What did you see before this?") and refers_to_past("What was there earlier?")
    assert not refers_to_past("What shape is this?") and not refers_to_past("How many shapes do you see?")
    mem = ConversationMemory(max_turns=8)
    for i in range(5):
        mem.add_user(f"question {i}", 1)
        mem.add_assistant(f"answer {i}")
    h = mem.history(max_turns=2)
    assert [m["role"] for m in h] == ["user", "assistant", "user", "assistant"]
    assert h[0]["content"][0]["text"].startswith("question 3")
    # the cached prefix the answerer pre-reads is exactly the prefix of the real prompt
    from rtagent.vision.keyframes import Selection
    full = mem.build_text("now?", Selection(), 0.0, max_turns=2)
    assert full[:-1] == mem.history(max_turns=2, notes=False)   # what the answerer pre-reads
    assert "[saw" in h[0]["content"][0]["text"] and "[saw" not in full[0]["content"][0]["text"]


def test_empty_final_transcript_falls_back_to_partial():
    """A decoder hiccup must not silently drop a turn whose words were already heard."""
    from concurrent.futures import ThreadPoolExecutor
    from rtagent.audio.perception import AudioPerception
    from rtagent.config import Settings
    from rtagent.events import EventBus, SpeechEnd

    async def go():
        ap = AudioPerception(Settings(), lambda f: 0.0, None, EventBus(), ThreadPoolExecutor(1))
        ap._last_partial = "What shape is"
        ev = SpeechEnd(sample=0, capture_ms=0.0, start_capture_ms=0.0, transcript="", detect_ms=0.0, asr_ms=0.0)
        assert ap._on_end("", None, ev).transcript == "What shape is"
        ok = SpeechEnd(sample=0, capture_ms=0.0, start_capture_ms=0.0, transcript="Hi there", detect_ms=0.0, asr_ms=0.0)
        assert ap._on_end("Hi there", None, ok).transcript == "Hi there"
        ap.close()
    asyncio.run(go())


def test_text_prefix_matches_real_prompt():
    """What the answerer pre-reads must be a literal prefix of the message it is later sent."""
    from rtagent.llm.providers import OllamaVLM
    from rtagent.vision.keyframes import Selection
    mem = ConversationMemory()
    buf = VisualBuffer()
    kf = _keyframe(buf, _scene_jpeg(4), 0)
    kf.caption = "Two objects: a red circle and a blue square."
    real = mem.build_text("What shape is this?", Selection(frames=[kf]), 500.0)
    text = OllamaVLM._messages(None, "sys", real)[-1]["content"]
    assert text.startswith(ConversationMemory.text_prefix(kf.caption))
    assert OllamaVLM._messages(None, "sys", mem.build_text("hi", Selection(), 0.0))[-1]["content"].startswith(
        ConversationMemory.text_prefix(""))
