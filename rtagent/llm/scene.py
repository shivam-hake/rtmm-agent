"""Deterministic scene analyser used by the offline *grounded* VLM.

It is deliberately simple (background subtraction + connected components +
colour/shape heuristics) and only understands the synthetic benchmark scenes
(coloured shapes).  Its purpose is to make the *visual information retention*
of the frame-selection pipeline measurable end-to-end without a GPU or API key:
if the right frame reaches the "model", the answer is right.
"""
from __future__ import annotations

import io
from collections import deque
from dataclasses import dataclass

import numpy as np
from PIL import Image

PALETTE = {
    "red": (215, 45, 45), "green": (45, 165, 70), "blue": (45, 85, 215),
    "yellow": (240, 210, 45), "orange": (245, 140, 35), "purple": (135, 60, 185),
    "pink": (240, 125, 185), "cyan": (45, 195, 210), "black": (25, 25, 25),
    "white": (250, 250, 250), "brown": (125, 80, 40),
}
_NAMES = list(PALETTE)
_RGB = np.array([PALETTE[n] for n in _NAMES], dtype=np.float32)
NUM_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


@dataclass
class Obj:
    color: str
    shape: str
    area: float
    cx: float
    cy: float

    def phrase(self) -> str:
        return f"{self.color} {self.shape}"


def _components(mask: np.ndarray, min_area: int) -> list[np.ndarray]:
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    comps = []
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if seen[y0, x0]:
            continue
        q = deque([(y0, x0)])
        seen[y0, x0] = True
        pts = []
        while q:
            y, x = q.popleft()
            pts.append((y, x))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    q.append((ny, nx))
        if len(pts) >= min_area:
            comps.append(np.array(pts))
    return comps


def analyze(jpeg: bytes) -> list[Obj]:
    im = Image.open(io.BytesIO(jpeg))
    im.draft("RGB", (160, 120))
    im = im.convert("RGB").resize((96, 72), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    bg = np.median(border, axis=0)
    mask = np.linalg.norm(a - bg, axis=-1) > 70
    objs = []
    for pts in _components(mask, min_area=30):
        y0, x0 = pts.min(0)
        y1, x1 = pts.max(0)
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        fill = len(pts) / float(bw * bh)
        col = np.median(a[pts[:, 0], pts[:, 1]], axis=0)
        color = _NAMES[int(np.argmin(np.linalg.norm(_RGB - col, axis=1)))]
        aspect = bw / bh
        if fill > 0.88:
            shape = "square" if 0.75 < aspect < 1.33 else "rectangle"
        elif fill > 0.66:
            shape = "circle"
        else:
            shape = "triangle"
        objs.append(Obj(color, shape, len(pts) / mask.size, (x0 + x1) / 2 / 96, (y0 + y1) / 2 / 72))
    objs.sort(key=lambda o: o.cx)
    return objs


def describe(objs: list[Obj]) -> str:
    if not objs:
        return "nothing in particular, just an empty background"
    parts = [f"{'an' if o.phrase()[0] in 'aeiou' else 'a'} {o.phrase()}" for o in objs]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
