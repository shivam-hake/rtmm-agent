"""Cheap per-frame visual features (~1-2 ms per 640x480 JPEG on one CPU core).

The JPEG is decoded with ``Image.draft`` which lets libjpeg scale by 1/2..1/8 in the
DCT domain, so we never pay for a full-resolution decode of frames we will drop.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image

THUMB_W, THUMB_H = 64, 48
GRID_W, GRID_H = 16, 12
CELL_THRESHOLD = 0.08    # per-cell colour change that counts as "changed" (noise+jitter stay < 0.04)


@dataclass
class FrameFeatures:
    blocks: np.ndarray      # (12, 16, 3) per-cell mean RGB, illumination-normalised
    hist: np.ndarray        # (64,) normalised RGB histogram (4x4x4)
    dhash: int              # 64-bit difference hash
    sharpness: float        # variance of Laplacian on the 160x120 gray image
    luma: float
    size: tuple[int, int]   # original (w, h)


def decode_small(jpeg: bytes, target=(160, 120)) -> tuple[Image.Image, tuple[int, int]]:
    im = Image.open(io.BytesIO(jpeg))
    size = im.size
    im.draft("RGB", target)
    return im.convert("RGB"), size


def extract(jpeg: bytes) -> FrameFeatures:
    im, size = decode_small(jpeg)
    small = im.resize((THUMB_W, THUMB_H), Image.BILINEAR)
    rgb = np.asarray(small, dtype=np.float32) / 255.0
    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    luma = float(gray.mean())
    # 16x12 grid of 4x4-pixel cells; dividing by mean luma cancels exposure/flicker changes
    blocks = rgb.reshape(GRID_H, THUMB_H // GRID_H, GRID_W, THUMB_W // GRID_W, 3).mean(axis=(1, 3))
    blocks = blocks * (0.5 / max(luma, 1e-3))
    # histogram on 4 levels per channel
    q = np.minimum((rgb * 4).astype(np.int32), 3)
    codes = q[..., 0] * 16 + q[..., 1] * 4 + q[..., 2]
    hist = np.bincount(codes.ravel(), minlength=64).astype(np.float32)
    hist /= hist.sum()
    # difference hash on a 9x8 gray image
    h9 = np.asarray(small.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (h9[:, 1:] > h9[:, :-1]).ravel()
    dhash = int(np.packbits(bits).view(">u8")[0])
    # sharpness (motion-blur detector) on the 160x120 image
    g = np.asarray(im.convert("L"), dtype=np.float32)
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    return FrameFeatures(blocks=blocks.astype(np.float32), hist=hist, dhash=dhash,
                         sharpness=float(lap.var()), luma=luma, size=size)


def distance(a: FrameFeatures, b: FrameFeatures) -> dict[str, float]:
    cell = np.abs(a.blocks - b.blocks).max(axis=-1)          # (12, 16) max channel change
    d_area = float(np.mean(cell > CELL_THRESHOLD))           # fraction of the view that changed
    d_hash = bin(a.dhash ^ b.dhash).count("1") / 64.0         # global structure
    d_hist = float(1.0 - np.sum(np.sqrt(a.hist * b.hist)))   # global colour distribution
    return {"area": d_area, "hash": d_hash, "hist": d_hist}


# Normalisers chosen so that novelty 1.0 ~= "~3 % of the view changed": a hand-held
# object appearing, swapped or recoloured.  Calibrated on bench/media.py video with
# camera jitter, sensor noise and +/-5 % flicker: same-view novelty p99 ~0.04, view changes >= 1.0.
SCALE = {"area": 0.03, "hash": 0.25, "hist": 0.25}
WEIGHT = {"area": 0.75, "hash": 0.15, "hist": 0.10}


def novelty(a: FrameFeatures, b: FrameFeatures) -> float:
    d = distance(a, b)
    return sum(WEIGHT[k] * d[k] / SCALE[k] for k in WEIGHT)
