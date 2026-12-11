"""Streaming vision-language model backends.

All backends expose ``async def stream(system, messages) -> AsyncIterator[str]``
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


class AnthropicVLM:
    """Claude via the official Anthropic SDK (streaming)."""

    name = "anthropic"

    def __init__(self, s):
        from anthropic import AsyncAnthropic

        self.s = s
        self.client = AsyncAnthropic()   # ANTHROPIC_API_KEY or `ant auth login` profile

    async def warmup(self) -> None:
        # Opens the TLS/HTTP connection pool so the first turn doesn't pay the handshake.
        try:
            await self.client.models.retrieve(self.s.anthropic_model)
        except Exception as e:  # pragma: no cover - network dependent
            log.warning("anthropic warmup failed: %s", e)

    async def stream(self, system: str, messages: list[dict]) -> AsyncIterator[str]:
        kw: dict = dict(
            model=self.s.anthropic_model,
            max_tokens=self.s.llm_max_tokens,
            system=system,
            messages=messages,
            output_config={"effort": self.s.anthropic_effort},
            cache_control={"type": "ephemeral"},   # caches the growing conversation prefix
        )
        if self.s.anthropic_fast:
            kw["speed"] = "fast"
        if self.s.anthropic_fallbacks:
            kw["betas"] = ["server-side-fallback-2026-07-01"]
            kw["fallbacks"] = "default"
        async with self.client.beta.messages.stream(**kw) as stream:
            async for text in stream.text_stream:
                yield text


class OllamaVLM:
    """Local open-weights VLM through Ollama's native /api/chat streaming endpoint."""

    name = "ollama"

    def __init__(self, s):
        import httpx

        self.s = s
        self.http = httpx.AsyncClient(base_url=s.ollama_host, timeout=60)

    async def warmup(self) -> None:
        try:   # loads the model into memory
            await self.http.post("/api/generate", json={"model": self.s.ollama_model,
                                                         "prompt": "", "keep_alive": "30m"})
        except Exception as e:  # pragma: no cover
            log.warning("ollama warmup failed: %s", e)

    async def stream(self, system: str, messages: list[dict]) -> AsyncIterator[str]:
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
        body = {"model": self.s.ollama_model, "messages": msgs, "stream": True,
                "keep_alive": "30m", "options": {"num_predict": self.s.llm_max_tokens}}
        async with self.http.stream("POST", "/api/chat", json=body) as r:
            async for line in r.aiter_lines():
                if line:
                    chunk = json.loads(line)
                    if t := chunk.get("message", {}).get("content"):
                        yield t
                    if chunk.get("done"):
                        break


class OpenAICompatVLM:
    """Any OpenAI-compatible streaming chat API with image input (default: Groq's free tier).

    Images are sent as base64 data URLs; tokens are read from the SSE stream as they arrive.
    """

    name = "openai-compat"

    def __init__(self, s):
        import os

        import httpx

        self.s = s
        groq = "groq.com" in s.openai_base_url
        key = (os.getenv("GROQ_API_KEY") if groq else None) or os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("set GROQ_API_KEY (free at console.groq.com) or OPENAI_API_KEY "
                               f"for {s.openai_base_url}")
        self.name = "groq" if groq else "openai-compat"
        self.http = httpx.AsyncClient(base_url=s.openai_base_url.rstrip("/"), timeout=60,
                                      headers={"Authorization": f"Bearer {key}"})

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

    async def stream(self, system: str, messages: list[dict]) -> AsyncIterator[str]:
        body = {"model": self.s.openai_model, "messages": self.convert(system, messages),
                "stream": True, "max_tokens": self.s.llm_max_tokens, "temperature": 0.3}
        for attempt in range(2):
            async with self.http.stream("POST", "/chat/completions", json=body) as r:
                if r.status_code == 429:
                    # free tiers rate-limit by tokens/minute: wait briefly once, else say so out loud
                    wait = self.retry_after(r.headers, (await r.aread()).decode("utf-8", "replace"))
                    if attempt == 0 and wait <= 2.5:
                        await asyncio.sleep(wait)
                        continue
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

    def __init__(self, s):
        self.s = s

    async def warmup(self) -> None:
        return None

    @staticmethod
    def _parse(messages: list[dict]) -> tuple[str, list[bytes], list[str]]:
        last = messages[-1]
        text, imgs = [], []
        for b in last["content"]:
            if b["type"] == "text":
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
        frames = [scene.analyze(j) for j in imgs]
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

    async def stream(self, system: str, messages: list[dict]) -> AsyncIterator[str]:
        answer = self.compose(messages)
        if self.s.grounded_ttft_ms > 0:
            await asyncio.sleep(self.s.grounded_ttft_ms / 1000)
        words = answer.split(" ")
        for i, w in enumerate(words):
            yield w + (" " if i < len(words) - 1 else "")
            if self.s.grounded_token_ms > 0:
                await asyncio.sleep(self.s.grounded_token_ms / 1000)
            else:
                await asyncio.sleep(0)


def NUM(n: int) -> str:
    return scene.NUM_WORDS[n] if 0 <= n < len(scene.NUM_WORDS) else str(n)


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
