"""Download the local CPU model stack into ./models (idempotent).

    silero_vad.onnx                                   Silero VAD (MIT)            ~2 MB
    sherpa-onnx-streaming-zipformer-en-20M-2023-02-17 streaming ASR (Apache-2.0)  ~120 MB archive
    sherpa-onnx-moonshine-tiny-en-int8                Moonshine ASR (MIT)         ~100 MB archive
    sherpa-onnx-moonshine-base-en-int8                Moonshine base ASR (MIT)    ~250 MB archive, more accurate
    vits-piper-en_US-amy-low                          Piper TTS voice (MIT/CC)    ~60 MB archive
    vits-piper-en_US-lessac-medium                    benchmark "user" voice      ~60 MB archive

Usage: python scripts/download_models.py [--models-dir models] [--only vad,moonshine,moonshine-base,asr,tts,user]
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REL = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
MODELS = {
    "vad": ("https://github.com/snakers4/silero-vad/raw/v5.1.2/src/silero_vad/data/silero_vad.onnx",
            "silero_vad.onnx"),
    "asr": (f"{REL}/asr-models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17.tar.bz2",
            "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17"),
    "moonshine": (f"{REL}/asr-models/sherpa-onnx-moonshine-tiny-en-int8.tar.bz2",
                  "sherpa-onnx-moonshine-tiny-en-int8"),
    "moonshine-base": (f"{REL}/asr-models/sherpa-onnx-moonshine-base-en-int8.tar.bz2",
                       "sherpa-onnx-moonshine-base-en-int8"),
    "tts": (f"{REL}/tts-models/vits-piper-en_US-amy-low.tar.bz2", "vits-piper-en_US-amy-low"),
    # second speaker, used only by the benchmark to simulate the *user's* voice
    "user": (f"{REL}/tts-models/vits-piper-en_US-lessac-medium.tar.bz2", "vits-piper-en_US-lessac-medium"),
}


def fetch(url: str, dest: Path) -> None:
    print(f"  GET {url}")
    with urllib.request.urlopen(url, timeout=60) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r    {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default=str(ROOT / "models"))
    ap.add_argument("--only", default="vad,moonshine,moonshine-base,asr,tts,user")
    a = ap.parse_args()
    out = Path(a.models_dir)
    out.mkdir(parents=True, exist_ok=True)
    for key in a.only.split(","):
        url, name = MODELS[key]
        target = out / name
        if target.exists():
            print(f"[{key}] {name} already present")
            continue
        print(f"[{key}] downloading {name}")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / Path(url).name
            fetch(url, tmp)
            if tmp.name.endswith(".tar.bz2"):
                with tarfile.open(tmp, "r:bz2") as tf:
                    tf.extractall(out, filter="data")
                # drop the fp32 duplicates of int8 ASR weights to save disk
                for p in (out / name).glob("*.onnx"):
                    if "int8" not in p.name and (out / name / p.name.replace(".onnx", ".int8.onnx")).exists() \
                            and not p.name.startswith("decoder"):
                        p.unlink()
            else:
                shutil.move(str(tmp), target)
        print(f"[{key}] ok -> {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
