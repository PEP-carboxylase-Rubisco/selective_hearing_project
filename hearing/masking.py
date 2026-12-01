"""Offline 16 kHz Mandarin pitch-contour masker."""
import numpy as np
from scipy.signal import find_peaks

RATE = 16000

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
    if not centers:
        return np.zeros_like(x), np.zeros_like(x), 180.0
    f = np.array(pitches)
    voiced = np.isfinite(f) & (np.array(levels) > max(levels)*.08)
    if voiced.sum() < 5:
        return np.zeros_like(x), np.zeros_like(x), 180.0
    t = np.arange(len(x))
    pitch = np.interp(t, np.array(centers)[voiced], f[voiced])
    env = np.interp(t, centers, np.array(levels)*voiced, left=0, right=0)
    return pitch, env, np.median(f[voiced])


def harmonic_masker(x, exponent=-1.25):
    """Return a voiced masker matched to the estimated target channel RMS."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected finite mono audio")
    if not x.size or not np.any(x):
        return np.zeros_like(x)
    pitch, env, median = contours(x)
    hz = np.clip(median*(pitch/median)**exponent, 80, 500)
    phase = np.cumsum(hz)*2*np.pi/RATE
    wave = env * sum(np.sin(h*phase)/h for h in range(1, 7))
    level = np.linalg.norm(wave)
    return wave*np.linalg.norm(x)/level if level else wave


def selective_mix(channels, target, target_gain=.25, keep_gain=1.25):
    if target not in channels:
        raise KeyError(target)
    selected = channels[target]
    keep = sum(x for key, x in channels.items() if key != target)
    attenuated = keep_gain*keep + target_gain*selected
    return attenuated, attenuated + target_gain*harmonic_masker(selected)
