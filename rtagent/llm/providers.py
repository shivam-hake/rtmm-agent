"""Streaming vision-language model backends.

All backends expose ``async def stream(system, messages, *, max_tokens=None, speak_errors=True)``
where ``messages`` use Anthropic-style content blocks (``text`` / base64 ``image``).
Cancelling the consuming task closes the underlying HTTP stream immediately.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
from typing import AsyncIterator

from . import scene

log = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a real-time voice assistant that can see the user's camera. "
    "Your reply is converted to speech as you write it, so: answer in one to three short "
    "spoken sentences; start with a short direct phrase that answers the question "
    "(five words or fewer) and then add detail; never use markdown, lists, emoji or URLs; "
    "spell out symbols. The images are keyframes from the live video, oldest first, each "
    "labelled with how long before the end of the user's utterance it was captured; the last "
    "image is what the camera sees now. Ground visual answers in the images and say so when "
    "something is not visible. The person on camera is the user you are talking to: address "
    "them as 'you', never as 'he', 'she' or 'the person'. Some turns carry no images because "
    "the question is about the conversation; answer those from the conversation. If your "
    "previous reply ends with '[interrupted]', the user cut you off at that point."
)

# Caption-ahead: the VLM describes each new keyframe in the background ...
CAPTION_PROMPT = (
    "You describe live camera frames for a voice assistant that cannot see them. First count the "
    "distinct objects carefully and start with that number, e.g. 'Three objects: ...'. Then list "
    "every one of them with its colour, shape, size and position (left, centre, right, top, "
    "bottom); then any readable text, and any person, what they wear, hold or do. Do not merge or "
    "skip objects. At most 35 words: no sizes in pixels, no mention of things that are absent, "
    "no preamble, no speculation."
)
CAPTION_REQUEST = "Describe this camera frame."

# ... and a fast text model answers from those descriptions.
TEXT_SYSTEM_PROMPT = SYSTEM_PROMPT.replace(
    "The images are keyframes from the live video, oldest first, each labelled with how long "
    "before the end of the user's utterance it was captured; the last image is what the camera "
    "sees now. Ground visual answers in the images and say so when something is not visible.",
    "You receive the camera as descriptions written moments ago by a vision model, oldest first, "
    "each labelled with how long before the end of the user's utterance it was captured; the last "
    "one is what the camera sees now. Treat them as your own sight: answer in the first person "
    "('I see ...'), never say 'described', 'description' or 'camera frame', and if they do not "
    "contain the answer say you cannot see it clearly. If the user asks what they asked or said "
    "earlier, repeat their previous question from the conversation. If 'this' or 'it' could mean "
    "several visible objects, name each of them. Example: the current view shows 'Two objects: a red "
    "circle on the left and a blue square on the right' and the user asks 'What shape is this?'; you "
    "answer 'I see two shapes: a red circle and a blue square.'")
assert TEXT_SYSTEM_PROMPT != SYSTEM_PROMPT
# Compact variant for small local answer models: every prompt token costs prefill time on a
# laptop GPU (~0.3-0.7 ms each), and a 1.5B model follows short rules better than long ones.
TEXT_SYSTEM_PROMPT_SMALL = (
    "You are a voice assistant. You see the user's camera only through the camera notes below each "
    "question; the 'current view' note is what you see now. Reply in one or two short spoken "
    "sentences in the first person ('I see ...'). No lists, markdown or emoji. Never mention notes or "
    "descriptions. If several objects could be meant, name each of them. If asked what the user "
    "asked before, repeat their previous question."
)
# how memory.build_text renders one described frame: "Camera (current view): <description>"
CAPTION_LINE = re.compile(r"^Camera \(([^)]*)\): (.*)$", re.S)


class AnthropicVLM:
    """Claude via the official Anthropic SDK (streaming)."""

    name = "anthropic"

    def __init__(self, s, model: str | None = None):
        from anthropic import AsyncAnthropic

        self.s = s
        self.model = model or s.anthropic_model
        self.client = AsyncAnthropic()   # ANTHROPIC_API_KEY or `ant auth login` profile

    async def warmup(self) -> None:
        # Opens the TLS/HTTP connection pool so the first turn doesn't pay the handshake.
        try:
            await self.client.models.retrieve(self.model)
        except Exception as e:  # pragma: no cover - network dependent
            log.warning("anthropic warmup failed: %s", e)

    async def stream(self, system: str, messages: list[dict], *, max_tokens: int | None = None,
                     speak_errors: bool = True) -> AsyncIterator[str]:
        kw: dict = dict(
            model=self.model,
            max_tokens=max_tokens or self.s.llm_max_tokens,
            system=system,
            messages=messages,
            output_config={"effort": self.s.anthropic_effort},
            cache_control={"type": "ephemeral"},   # caches the growing conversation prefix
        )
        if self.s.anthropic_fast:
            kw["speed"] = "fast"
        if self.s.anthropic_fallbacks and not self.model.startswith("claude-haiku"):
            # server-side refusal fallbacks exist for Opus/Sonnet/Fable-class models, not Haiku
            kw["betas"] = ["server-side-fallback-2026-07-01"]
            kw["fallbacks"] = "default"
        async with self.client.beta.messages.stream(**kw) as stream:
            async for text in stream.text_stream:
                yield text


class OllamaVLM:
    """Local open-weights VLM through Ollama's native /api/chat streaming endpoint."""

    name = "ollama"

    def __init__(self, s, model: str | None = None):
        import httpx

        self.s = s
        self.model = model or s.ollama_model
        self.http = httpx.AsyncClient(base_url=s.ollama_host, timeout=60)

    warm_system: str | None = None   # system prompt to pre-read at startup (answerer role)

    async def warmup(self) -> None:
        try:   # loads the model into memory
            await self.http.post("/api/generate", json={"model": self.model, "prompt": "",
                                                         "keep_alive": "30m", "options": self._options(1)})
            if self.warm_system:   # pre-read the long system prompt: Ollama reuses it as a cached prefix
                await self.http.post("/api/chat", json={
                    "model": self.model, "stream": False, "keep_alive": "30m", "options": self._options(1),
                    "messages": [{"role": "system", "content": self.warm_system},
                                 {"role": "user", "content": "Hello."}]})
        except Exception as e:  # pragma: no cover
            log.warning("ollama warmup failed: %s", e)

    async def ping(self) -> None:
        """Tiny request that keeps a laptop GPU at full clock while the user is talking."""
        try:
            await self.http.post("/api/generate", json={"model": self.model, "prompt": "hi", "stream": False,
                                                         "keep_alive": "30m", "options": self._options(1)})
        except Exception as e:  # pragma: no cover
            log.debug("ollama ping failed: %s", e)

    async def prewarm(self, system: str, history: list[dict], user_prefix: str = ".") -> None:
        """Read the prompt prefix ahead of time (called when the user starts speaking).

        A laptop GPU clocks down between turns, doubling prompt-reading time; this request
        wakes it, and Ollama keeps the prefix cached so only the new question is read later."""
        try:
            await self.http.post("/api/chat", json={
                "model": self.model, "stream": False, "keep_alive": "30m", "options": self._options(1),
                "messages": self._messages(system, history + [{"role": "user", "content": user_prefix}])})
        except Exception as e:  # pragma: no cover
            log.debug("ollama prewarm failed: %s", e)

    def _options(self, num_predict: int) -> dict:
        o = {"num_predict": num_predict, "temperature": self.s.ollama_temperature}
        if self.s.ollama_num_thread:
            o["num_thread"] = self.s.ollama_num_thread
        return o

    def _messages(self, system: str, messages: list[dict]) -> list[dict]:
        msgs = [{"role": "system", "content": system}]
        for m in messages:
            text, images = [], []
            for b in m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]:
                if b["type"] == "text":
                    text.append(b["text"])
                elif b["type"] == "image":
                    images.append(b["source"]["data"])
            d = {"role": m["role"], "content": "\n".join(text)}
            if images:
                d["images"] = images
            msgs.append(d)
        return msgs

    async def stream(self, system: str, messages: list[dict], *, max_tokens: int | None = None,
                     speak_errors: bool = True) -> AsyncIterator[str]:
        msgs = self._messages(system, messages)
        body = {"model": self.model, "messages": msgs, "stream": True,
                "keep_alive": "30m", "options": self._options(max_tokens or self.s.llm_max_tokens)}
        async with self.http.stream("POST", "/api/chat", json=body) as r:
            async for line in r.aiter_lines():
                if line:
                    chunk = json.loads(line)
                    if t := chunk.get("message", {}).get("content"):
                        yield t
                    if chunk.get("done"):
                        if self.s.log_prompts:   # where the time went inside Ollama
                            log.info("ollama %s: prompt %s tok in %.0f ms (load %.0f ms), %s tok out",
                                     self.model, chunk.get("prompt_eval_count"),
                                     chunk.get("prompt_eval_duration", 0) / 1e6,
                                     chunk.get("load_duration", 0) / 1e6, chunk.get("eval_count"))
                        break


class RateLimited(RuntimeError):
    def __init__(self, wait_s: float):
        super().__init__(f"rate limited, retry in {wait_s:.1f}s")
        self.wait_s = wait_s


class OpenAICompatVLM:
    """Any OpenAI-compatible streaming chat API with image input (default: Groq's free tier).

    Images are sent as base64 data URLs; tokens are read from the SSE stream as they arrive.
    """

    name = "openai-compat"

    def __init__(self, s, model: str | None = None, extra_body: dict | None = None):
        import os

        import httpx

        self.s = s
        self.model = model or s.openai_model
        self.extra_body = extra_body or {}
        groq = "groq.com" in s.openai_base_url
        key = (os.getenv("GROQ_API_KEY") if groq else None) or os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("set GROQ_API_KEY (free at console.groq.com) or OPENAI_API_KEY "
                               f"for {s.openai_base_url}")
        self.name = "groq" if groq else "openai-compat"
        # keep the TLS connection open across conversational pauses (httpx default: 5 s idle)
        self.http = httpx.AsyncClient(base_url=s.openai_base_url.rstrip("/"), timeout=60,
                                      headers={"Authorization": f"Bearer {key}"},
                                      limits=httpx.Limits(keepalive_expiry=120))

    async def warmup(self) -> None:
        try:   # opens the TLS connection so the first turn does not pay for the handshake
            await self.http.get("/models")
        except Exception as e:  # pragma: no cover
            log.warning("openai-compatible warmup failed: %s", e)

    @staticmethod
    def convert(system: str, messages: list[dict]) -> list[dict]:
        out = [{"role": "system", "content": system}]
        for m in messages:
            blocks = m["content"] if isinstance(m["content"], list) else [{"type": "text", "text": m["content"]}]
            parts = []
            for b in blocks:
                if b["type"] == "text":
                    parts.append({"type": "text", "text": b["text"]})
                elif b["type"] == "image":
                    src = b["source"]
                    url = f"data:{src.get('media_type', 'image/jpeg')};base64,{src['data']}"
                    parts.append({"type": "image_url", "image_url": {"url": url}})
            if all(p["type"] == "text" for p in parts):
                out.append({"role": m["role"], "content": "\n".join(p["text"] for p in parts)})
            else:
                out.append({"role": m["role"], "content": parts})
        return out

    async def stream(self, system: str, messages: list[dict], *, max_tokens: int | None = None,
                     speak_errors: bool = True) -> AsyncIterator[str]:
        body = {"model": self.model, "messages": self.convert(system, messages),
                "stream": True, "max_tokens": max_tokens or self.s.llm_max_tokens, "temperature": 0.3,
                **self.extra_body}
        for attempt in range(2):
            async with self.http.stream("POST", "/chat/completions", json=body) as r:
                if r.status_code == 429:
                    # free tiers rate-limit by tokens/minute: wait briefly once, else say so out loud
                    wait = self.retry_after(r.headers, (await r.aread()).decode("utf-8", "replace"))
                    if attempt == 0 and wait <= 2.5:
                        await asyncio.sleep(wait)
                        continue
                    if not speak_errors:
                        raise RateLimited(wait)
                    yield (f"Sorry, the free model is rate limited right now. "
                           f"Please ask again in about {max(1, round(wait))} seconds.")
                    return
                if r.status_code != 200:
                    raise RuntimeError(f"{self.name} HTTP {r.status_code}: {(await r.aread())[:300]!r}")
                async for chunk in self._sse(r):
                    yield chunk
                return

    @staticmethod
    def retry_after(headers, body: str) -> float:
        """Seconds to wait from a 429: ``retry-after`` header, else the 'try again in Xs' hint."""
        try:
            return float(headers.get("retry-after"))
        except (TypeError, ValueError):
            m = re.search(r"try again in ([0-9.]+)(ms|s)", body)
            if m:
                return float(m.group(1)) / (1000 if m.group(2) == "ms" else 1)
            return 10.0

    @staticmethod
    async def _sse(r) -> AsyncIterator[str]:
        async for line in r.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            choices = json.loads(data).get("choices") or []
            if choices and (t := (choices[0].get("delta") or {}).get("content")):
                yield t


class GroundedVLM:
    """Offline, deterministic VLM stand-in for reproducible benchmarks.

    It *actually looks at the frames it receives* (see :mod:`scene`) and answers
    colour / shape / count / "what was before" / conversation-memory questions, so
    a wrong frame selection yields a wrong answer.  Token streaming cadence and an
    optional time-to-first-token are configurable to emulate a hosted model.
    """

    name = "grounded"

    def __init__(self, s, ttft_ms: float | None = None):
        self.s = s
        self.ttft_ms = s.grounded_ttft_ms if ttft_ms is None else ttft_ms

    # ---- caption-ahead support: describe a frame / read descriptions back -----------------
    @staticmethod
    def caption_text(objs: list) -> str:
        if not objs:
            return "An empty, evenly lit gray background; no objects."
        n = len(objs)
        return f"{NUM(n).capitalize()} object{'s' if n != 1 else ''} on a gray background: {scene.describe(objs)}."

    _CAPTION_OBJ = re.compile(r"\b(" + "|".join(scene.PALETTE) + r") ([a-z]+)\b")

    @classmethod
    def parse_caption(cls, text: str) -> list:
        if "no objects" in text:
            return []
        body = text.split(":", 1)[-1]
        return [scene.Obj(c, sh, 0.0, 0.0, 0.0) for c, sh in cls._CAPTION_OBJ.findall(body)]

    async def warmup(self) -> None:
        return None

    @staticmethod
    def _parse(messages: list[dict]) -> tuple[str, list[bytes], list[str]]:
        last = messages[-1]
        text, imgs = [], []
        for b in last["content"]:
            if b["type"] == "text":
                m = CAPTION_LINE.match(b["text"])
                if m:                                  # text route: description instead of pixels
                    imgs.append(m.group(2))
                else:
                    text.append(b["text"])
            elif b["type"] == "image":
                imgs.append(base64.b64decode(b["source"]["data"]))
        history = []
        for m in messages[:-1]:
            if m["role"] == "user":
                c = m["content"]
                history.append(" ".join(b.get("text", "") for b in c) if isinstance(c, list) else c)
        q = text[-1] if text else ""
        q = re.sub(r"^.*?user said:\s*", "", q, flags=re.S | re.I)
        return q.lower(), imgs, history

    def compose(self, messages: list[dict]) -> str:
        q, imgs, history = self._parse(messages)
        frames = [self.parse_caption(j) if isinstance(j, str) else scene.analyze(j) for j in imgs]
        now = frames[-1] if frames else []
        if any(k in q for k in ("what did i ask", "what was my question", "previous question",
                                "what did i say")):
            if history:
                prev = re.sub(r"^.*?user said:\s*", "", history[-1], flags=re.S | re.I)
                prev = re.sub(r"\s*\[saw \d+ camera frames?\]", "", prev).strip()
                return f"You asked: {prev}"
            return "This is the first thing you've asked me."
        if any(k in q for k in ("before", "previous", "earlier", "last thing", "first thing")):
            older = [f for f in frames[:-1] if f and [o.phrase() for o in f] != [o.phrase() for o in now]]
            if older:
                pick = older[0] if "first" in q else older[-1]
                return f"Before this, you showed me {scene.describe(pick)}."
            return f"I've only seen {scene.describe(now)} so far."
        if any(k in q for k in ("detail", "everything", "long", "story", "explain")):
            desc = scene.describe(now)
            seen = [scene.describe(f) for f in frames if f]
            extra = " ".join(
                f"Earlier I noticed {d}, which stood out against the plain background." for d in seen[:-1])
            return (f"Sure, here is a detailed description. Right now I can see {desc}. "
                    f"{extra} The background is a soft, evenly lit gray, and the objects have clean "
                    "edges, bright saturated colours and simple geometric outlines. Their positions "
                    "are fairly central in the frame and nothing else is moving in the scene. If you "
                    "move the camera or hold up something new, I will notice the change and can "
                    "describe it to you as well, including its colour, its shape and how many "
                    "objects there are in total.")
        if not now:
            return "I don't see any object right now, just an empty background."
        if "how many" in q or "count" in q or "number" in q:
            n = len(now)
            word = NUM(n)
            return f"I can see {word} {'shape' if n == 1 else 'shapes'}: {scene.describe(now)}."
        if "colo" in q:
            cols = sorted({o.color for o in now}, key=[o.color for o in now].index)
            return f"It's {' and '.join(cols)}. I see {scene.describe(now)}."
        if "shape" in q:
            shapes = sorted({o.shape for o in now}, key=[o.shape for o in now].index)
            return f"{'It is a' if len(shapes) == 1 else 'I see a'} {' and a '.join(shapes)}. Specifically, {scene.describe(now)}."
        return f"I see {scene.describe(now)}."

    async def stream(self, system: str, messages: list[dict], *, max_tokens: int | None = None,
                     speak_errors: bool = True) -> AsyncIterator[str]:
        if system == CAPTION_PROMPT:
            imgs = self._parse(messages)[1]
            answer = self.caption_text(scene.analyze(imgs[-1]) if imgs else [])
        else:
            answer = self.compose(messages)
        if self.ttft_ms > 0:
            await asyncio.sleep(self.ttft_ms / 1000)
        words = answer.split(" ")
        for i, w in enumerate(words):
            yield w + (" " if i < len(words) - 1 else "")
            if self.s.grounded_token_ms > 0:
                await asyncio.sleep(self.s.grounded_token_ms / 1000)
            else:
                await asyncio.sleep(0)


def NUM(n: int) -> str:
    return scene.NUM_WORDS[n] if 0 <= n < len(scene.NUM_WORDS) else str(n)


def load_answer_llm(s):
    """Fast text model for caption-ahead answering (None = answer with the VLM directly)."""
    kind = (s.answer_llm or "").lower()
    if not kind:
        return None
    if kind in ("groq", "openai"):
        # reasoning models (e.g. gpt-oss) think before the first spoken token: keep that short
        extra = ({"reasoning_effort": s.answer_reasoning_effort}
                 if s.answer_reasoning_effort and "gpt-oss" in s.answer_model else {})
        m = OpenAICompatVLM(s, model=s.answer_model, extra_body=extra)
        m.name = f"{m.name}:{s.answer_model}"
        return m
    if kind == "anthropic":
        m = AnthropicVLM(s, model=s.answer_model if s.answer_model.startswith("claude") else None)
        m.name = f"anthropic:{m.model}"
        return m
    if kind == "ollama":                         # small local text model: no network, no rate limit
        m = OllamaVLM(s, model=s.answer_model)
        m.name = f"ollama:{s.answer_model}"
        # TEXT_SYSTEM_PROMPT_SMALL was tried: fewer tokens, but the 1.5B model then narrated
        # ("The user asked ...") instead of answering, so the full prompt is kept
        m.text_system = m.warm_system = TEXT_SYSTEM_PROMPT
        return m
    if kind == "grounded":
        m = GroundedVLM(s, ttft_ms=s.answer_grounded_ttft_ms)
        m.name = "grounded-text"
        return m
    raise ValueError(f"unknown answer_llm {s.answer_llm!r}")


def load_vlm(s):
    if s.vlm == "anthropic":
        return AnthropicVLM(s)
    if s.vlm == "ollama":
        return OllamaVLM(s)
    if s.vlm in ("groq", "openai"):
        return OpenAICompatVLM(s)
    if s.vlm == "grounded":
        return GroundedVLM(s)
    raise ValueError(f"unknown VLM backend {s.vlm!r}")
