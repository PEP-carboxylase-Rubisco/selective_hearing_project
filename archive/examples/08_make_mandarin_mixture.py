"""Build a two-speaker Mandarin mixture from the downloaded subset.

The result is an offline test signal for the channel and masking stages. It
keeps both clean references, so later separation metrics can be computed.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "data" / "mandarin" / "manifest.csv"
OUTPUT = ROOT / "data" / "mixtures"
TARGET_RATE = 16_000


def rms(signal: np.ndarray) -> float:
    return float(np.sqrt(np.mean(signal**2)) + 1e-12)


def load_mono(path: Path) -> tuple[np.ndarray, int]:
    signal, rate = sf.read(path, dtype="float32")
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    if rate != TARGET_RATE:
        signal = resample_poly(signal, TARGET_RATE, rate).astype(np.float32)
    return signal, TARGET_RATE


def fit_with_offset(signal: np.ndarray, length: int, offset: int) -> np.ndarray:
    output = np.zeros(length, dtype=np.float32)
    end = min(length, offset + len(signal))
    if end > offset:
        output[offset:end] = signal[: end - offset]
    return output


def write_wav(path: Path, signal: np.ndarray) -> None:
    peak = np.max(np.abs(signal))
    if peak > 0.99:
        signal = signal * (0.99 / peak)
    sf.write(path, signal, TARGET_RATE, subtype="PCM_16")


def main() -> None:
    if not MANIFEST.exists():
        raise FileNotFoundError(
            f"{MANIFEST} is missing. Run archive/aishell/download_mandarin_data.py first."
        )

    speakers: dict[str, list[Path]] = defaultdict(list)
    with MANIFEST.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            speakers[row["speaker_id"]].append(ROOT / row["path"])

    selected = sorted(speakers)[:2]
    if len(selected) < 2:
        raise RuntimeError("At least two speakers are required.")

    source_a, _ = load_mono(speakers[selected[0]][0])
    source_b, _ = load_mono(speakers[selected[1]][0])
    offset_b = round(0.25 * TARGET_RATE)
    length = max(len(source_a), offset_b + len(source_b))

    source_a = fit_with_offset(source_a, length, 0)
    source_b = fit_with_offset(source_b, length, offset_b)
    source_a = source_a / rms(source_a) * 0.10
    source_b = source_b / rms(source_b) * 0.10
    mixture = source_a + source_b

    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_wav(OUTPUT / "mandarin_source_A.wav", source_a)
    write_wav(OUTPUT / "mandarin_source_B.wav", source_b)
    write_wav(OUTPUT / "mandarin_mix_A_B.wav", mixture)
    print(f"Speakers: {selected[0]} + {selected[1]}")
    print(f"Saved {OUTPUT / 'mandarin_mix_A_B.wav'}")


if __name__ == "__main__":
    main()
