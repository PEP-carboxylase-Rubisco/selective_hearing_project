"""Render recorded Mandarin tones with flat and inverse harmonic maskers.
Requires numpy, scipy and ffmpeg. Run from the project root.
Recordings: Chen Wang, audio-cmn (CC BY-SA); renders share that license.
"""
import csv
import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy.io import wavfile
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hearing.masking import harmonic_masker

RATE = 16000
OUT = Path("results/ma_verified")


def render(tone):
    source = Path(f"data/tone_pilot/cmn-ma{tone}.mp3")
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(source),
                                   "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"])
    x = np.frombuffer(raw, dtype="<f4").astype(float)
    signals = {"clean": x}
    for name, exponent in [("flat", 0), ("inverse", -1.25)]:
        signals[name] = x + harmonic_masker(x, exponent)
    gain = .95 / max(np.max(np.abs(y)) for y in signals.values())
    decoded = {}
    for name, y in signals.items():
        path = OUT / f"ma{tone}_{name}.wav"
        wavfile.write(path, RATE, np.rint(y*gain*32767).astype(np.int16))
        fs, pcm = wavfile.read(path)
        assert fs == RATE and pcm.shape == x.shape
        decoded[name] = pcm.astype(float)/32768
    rows = []
    for name in ["flat", "inverse"]:
        y = decoded[name]
        clean = decoded["clean"]
        ratio = 20*np.log10(np.linalg.norm(clean)/np.linalg.norm(y-clean))
        peak = max(abs(y))
        assert abs(ratio) < .01 and peak < .951
        rows.append([tone, name, ratio, peak])
    assert not np.array_equal(decoded["flat"], decoded["inverse"])
    return rows


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [row for tone in range(1, 5) for row in render(tone)]
    with (OUT/"checks.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["tone","condition","measured_snr_db","peak_full_scale"])
        writer.writerows(rows)
    for filename in ("listen.html", "CREDITS.txt"):
        shutil.copyfile(Path("experiments/ma_pilot")/filename, OUT/filename)
