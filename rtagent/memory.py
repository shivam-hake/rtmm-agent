"""Conversation memory and prompt assembly.

Context-window policy: images are attached **only to the current user turn**;
earlier turns keep their text plus a one-line note of how many frames were
shown.  The prompt therefore grows by ~text only per turn (cache-friendly: the
prefix of earlier turns is byte-stable, so prompt caching keeps hitting).
Interrupted assistant turns are stored truncated to what the user actually heard.
"""
from __future__ import annotations

import base64
import re

from .vision.keyframes import Selection


_NOTE = re.compile(r"\s*\[saw \d+ camera frames?\]")


class ConversationMemory:
    def __init__(self, max_turns: int = 8):
        self.max_turns = max_turns
        self.turns: list[dict] = []

    def add_user(self, text: str, n_frames: int) -> None:
        note = f" [saw {n_frames} camera frame{'s' if n_frames != 1 else ''}]" if n_frames else ""
        self._append("user", text + note)

    def add_assistant(self, text: str) -> None:
        if text.strip():
            self._append("assistant", text.strip())

    def _append(self, role: str, text: str) -> None:
        if self.turns and self.turns[-1]["role"] == role:
            self.turns[-1]["text"] += "\n" + text
        else:
            self.turns.append({"role": role, "text": text})
        # keep at most max_turns exchanges, and always start with a user turn
        excess = len(self.turns) - 2 * self.max_turns
        if excess > 0:
            self.turns = self.turns[excess:]
        while self.turns and self.turns[0]["role"] != "user":
            self.turns.pop(0)

    def clear(self) -> None:
        self.turns.clear()

    @staticmethod
    def _label(i: int, n: int, kf, utt_end_ms: float) -> str:
        ago = max(0.0, (utt_end_ms - kf.capture_ms) / 1000.0)
        return "current view" if i == n - 1 else f"{ago:.1f}s before you finished speaking"

    def build(self, user_text: str, sel: Selection, utt_end_ms: float) -> list[dict]:
        """Prompt for the VLM: selected frames as images on the current turn."""
        content: list[dict] = []
        n = len(sel.frames)
        for i, kf in enumerate(sel.frames):
            content.append({"type": "text", "text": f"Frame {i + 1} ({self._label(i, n, kf, utt_end_ms)}):"})
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": "image/jpeg",
                "data": base64.b64encode(kf.model_jpeg).decode()}})
        return self._finish(content, user_text)

    def build_text(self, user_text: str, sel: Selection, utt_end_ms: float,
                   max_turns: int | None = None) -> list[dict]:
        """Prompt for the fast text model: the same frames as their background descriptions."""
        n = len(sel.frames)
        content = [{"type": "text", "text": f"Camera ({self._label(i, n, kf, utt_end_ms)}): {kf.caption}"}
                   for i, kf in enumerate(sel.frames)]
        if n:   # small models follow a reminder next to the question far better than one in the system prompt
            user_text += " (If several objects could be meant, name each of them.)"
        return self._finish(content, user_text, max_turns, notes=False)

    @staticmethod
    def text_prefix(current_caption: str) -> str:
        """Start of the text-route user message when ``current_caption`` is the current view
        (what the answer model can pre-read before the question is known)."""
        return (f"Camera (current view): {current_caption}\nThe user said:" if current_caption
                else "The user said:")

    def history(self, max_turns: int | None = None, notes: bool = True) -> list[dict]:
        """Earlier turns only (the stable prompt prefix), at most ``max_turns`` exchanges.
        ``notes=False`` drops the "[saw N camera frames]" annotations (a small text model repeats them)."""
        turns = self.turns if max_turns is None else self.turns[-2 * max_turns:]
        while turns and turns[0]["role"] != "user":
            turns = turns[1:]
        out = []
        for t in turns:
            text = t["text"] if notes else _NOTE.sub("", t["text"])
            out.append({"role": t["role"], "content": [{"type": "text", "text": text}]})
        return out

    def _finish(self, content: list[dict], user_text: str, max_turns: int | None = None,
                notes: bool = True) -> list[dict]:
        msgs = self.history(max_turns, notes)
        content.append({"type": "text", "text": f"The user said: {user_text}"})
        if msgs and msgs[-1]["role"] == "user":
            msgs[-1]["content"].extend(content)
        else:
            msgs.append({"role": "user", "content": content})
        return msgs
