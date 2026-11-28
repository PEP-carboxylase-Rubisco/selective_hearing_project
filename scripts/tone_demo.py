"""Generate four idealized /a/ contours and controlled masking comparisons."""
import numpy as np
from scipy.io import wavfile
from pathlib import Path
import sys

rate = 16000
u = np.linspace(0, 1, 7200)
envelope = np.sin(np.pi * u) ** 0.8
gap = np.zeros(1600)
contours = [(210, 210, 210), (145, 175, 220), (170, 110, 165), (235, 170, 110)]

def vowel(f0):
    phase = 2 * np.pi * np.cumsum(f0) / rate
    signal = np.zeros_like(f0)
    for k in range(1, 17):
        hz = k * f0
        weight = 0.16 / k + np.exp(-((hz-750)/125)**2) + 0.45*np.exp(-((hz-1250)/160)**2)
        signal += weight * np.sin(k * phase)
    return envelope * signal

def sequence(exponent):
    parts = []
    for points in contours:
        pitch = np.interp(u, [0, .5, 1], points)
        parts.extend([vowel(180 * (pitch/180)**exponent), gap])
    return np.concatenate(parts)

target = sequence(1)
segments = [target]
for exponent in [0, -1.25]:
    masker = sequence(exponent)
    masker *= np.linalg.norm(target) / np.linalg.norm(masker)
    print(exponent, 'SNR dB', 20*np.log10(np.linalg.norm(target)/np.linalg.norm(masker)))
    segments.append(target + masker)
demo = np.concatenate([np.r_[s, np.zeros(rate//2)] for s in segments])
path = Path(sys.argv[1])
wavfile.write(path, rate, np.round(28000*demo/max(abs(demo))).astype(np.int16))
fs, check = wavfile.read(path)
print(fs, len(check)/fs, max(abs(check)))
