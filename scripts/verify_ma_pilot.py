"""Render recorded Mandarin tones with flat and inverse harmonic maskers.
Requires numpy, scipy and ffmpeg. Run from the project root.
Recordings: Chen Wang, audio-cmn (CC BY-SA); renders share that license.
"""
import csv
import subprocess
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import find_peaks

RATE = 16000
OUT = Path("results/ma_verified")


def contours(x):
    centers, pitches, levels = [], [], []
    for start in range(0, len(x) - 640 + 1, 160):
        frame = x[start:start+640]
        frame = frame - frame.mean()
        levels.append(np.sqrt(np.mean(frame**2)))
        centers.append(start + 320)
        scores = [np.dot(frame[:-k], frame[k:]) /
                  (np.linalg.norm(frame[:-k])*np.linalg.norm(frame[k:]) + 1e-12)
                  for k in range(32, 201)]
        peaks = find_peaks(scores)[0]
        candidates = [k for k in peaks if scores[k] > max(.65, .92*max(scores))]
        pitches.append(RATE/(32+candidates[0]) if candidates else np.nan)
    f = np.array(pitches)
    voiced = np.isfinite(f) & (np.array(levels) > max(levels)*.08)
    if voiced.sum() < 5:
        raise ValueError("Insufficient voiced frames")
    t = np.arange(len(x))
    pitch = np.interp(t, np.array(centers)[voiced], f[voiced])
    env = np.interp(t, centers, np.array(levels)*voiced, left=0, right=0)
    return pitch, env, np.median(f[voiced])


def render(tone):
    source = Path(f"data/tone_pilot/cmn-ma{tone}.mp3")
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(source),
                                   "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"])
    x = np.frombuffer(raw, dtype="<f4").astype(float)
    pitch, env, median = contours(x)
    signals = {"clean": x}
    for name, exponent in [("flat", 0), ("inverse", -1.25)]:
        hz = np.clip(median*(pitch/median)**exponent, 80, 500)
        phase = np.cumsum(hz)*2*np.pi/RATE
        masker = env * sum(np.sin(h*phase)/h for h in range(1, 7))
        signals[name] = x + masker*np.linalg.norm(x)/np.linalg.norm(masker)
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
