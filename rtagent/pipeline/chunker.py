"""Incremental text -> speakable chunk segmentation for streaming TTS.

The first chunk is emitted as early as possible (>= 3 words at a clause/sentence
boundary, or forced at 5 words) because its synthesis time sits directly on the
TTFAB critical path.  Later chunks prefer sentence boundaries (better prosody)
while the first chunk is playing, so they are never on the critical path.
"""
from __future__ import annotations

import re

_ABBREV = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "approx", "no"}
_MD = re.compile(r"(\*\*|__|`+|^#+\s*|^\s*[-*]\s+)", re.M)
_URL = re.compile(r"https?://\S+")
_EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")


def clean(text: str) -> str:
    text = _URL.sub("a link", text)
    text = _MD.sub("", text)
    text = _EMOJI.sub("", text)
    return text


class SpeechChunker:
    def __init__(self, first_min_words=3, first_max_words=5, min_words=6, max_words=24):
        self.first_min, self.first_max = first_min_words, first_max_words
        self.min_words, self.max_words = min_words, max_words
        self.buf = ""
        self.emitted = 0

    @staticmethod
    def _is_sentence_end(buf: str, i: int) -> bool:
        ch = buf[i]
        if ch in "!?":
            return True
        if ch != ".":
            return False
        if i + 1 < len(buf) and not buf[i + 1].isspace():
            return False                       # 3.5, e.g. mid-token
        if i > 0 and buf[i - 1].isdigit() and i + 1 >= len(buf):
            return False                       # "costs 3." may continue as "3.5"
        word = re.findall(r"[A-Za-z.]+$", buf[:i])
        return not (word and word[0].lower().rstrip(".") in _ABBREV)

    def _boundaries(self, buf: str):
        for i, ch in enumerate(buf):
            nxt_ok = i + 1 >= len(buf) or buf[i + 1].isspace()
            if ch in ".!?" and self._is_sentence_end(buf, i):
                yield i + 1, "sentence"
            elif ch in ",;:—" and nxt_ok and i + 1 < len(buf):
                yield i + 1, "clause"

    def push(self, text: str) -> list[str]:
        self.buf += clean(text)
        out = []
        while True:
            chunk = self._take()
            if chunk is None:
                break
            out.append(chunk)
        return out

    def _take(self) -> str | None:
        buf = self.buf
        first = self.emitted == 0
        lo = self.first_min if first else self.min_words
        hi = self.first_max if first else self.max_words
        cut = None
        for end, kind in self._boundaries(buf):
            n = len(buf[:end].split())
            if kind == "sentence" and n >= 2:
                cut = end
                break
            if kind == "clause" and n >= lo:
                cut = end
                break
        if cut is None:
            # no punctuation yet: force a cut after `hi` *complete* words
            words = list(re.finditer(r"\S+", buf))
            complete = len(words) if buf[-1:].isspace() else len(words) - 1
            if complete >= hi:
                cut = words[hi - 1].end()
        if cut is None:
            return None
        chunk = buf[:cut].strip()
        self.buf = buf[cut:].lstrip()
        if not chunk:
            return None
        self.emitted += 1
        return chunk

    def flush(self) -> list[str]:
        rest = self.buf.strip()
        self.buf = ""
        if rest and any(c.isalnum() for c in rest):
            self.emitted += 1
            return [rest]
        return []
