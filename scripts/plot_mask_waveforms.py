"""Plot synchronized dry, additive, and output WAVs at a shared scale."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile


def read(path):
    rate, wav = wavfile.read(path)
    if wav.ndim != 1 or not wav.size:
        raise ValueError(f"Expected nonempty mono WAV: {path}")
    if np.issubdtype(wav.dtype, np.signedinteger):
        wav = wav.astype(float) / -np.iinfo(wav.dtype).min
    elif wav.dtype == np.uint8:
        wav = (wav.astype(float) - 128) / 128
    elif not np.issubdtype(wav.dtype, np.floating):
        raise ValueError(f"Unsupported WAV sample format: {wav.dtype}")
    if not np.isfinite(wav).all():
        raise ValueError(f"Nonfinite samples in {path}")
    return rate, wav.astype(float)


def draw(dry_path, additive_path, output_path, figure_path, start=0., end=None):
    files = [read(path) for path in (dry_path, additive_path, output_path)]
    rate = files[0][0]
    signals = [wave for _, wave in files]
    if any(sr != rate or len(wave) != len(signals[0]) for sr, wave in files):
        raise ValueError("WAV tracks must be aligned and have the same length and sample rate")
    # PCM exports can differ by the quantization of all three tracks.
    error = np.max(np.abs(signals[0] + signals[1] - signals[2]))
    if error > 5e-5:
        raise ValueError(f"Dry + additive does not match output (peak error {error:.3g})")
    duration = len(signals[0]) / rate
    end = duration if end is None else end
    if not 0 <= start < end <= duration:
        raise ValueError("Require 0 <= start < end <= WAV duration")
    lo, hi = round(start * rate), round(end * rate)
    if hi <= lo:
        raise ValueError("Time range must span at least one sample")

    fig, axes = plt.subplots(3, 1, sharex=True, sharey=True, figsize=(11, 6.5))
    names = ("1   Original target / dry input", "2   Additive masking signal",
             "3   Combined output = 1 + 2")
    colors = ("#174769", "#a34f26", "#167363")
    stride = max(1, (hi - lo) // 1800)
    indices = np.arange(lo, hi, stride)
    limit = max(max(np.max(np.abs(y[lo:hi])) for y in signals), 1e-4) * 1.08
    for ax, signal, name, color in zip(axes, signals, names, colors):
        section = signal[lo:hi]
        if stride == 1:
            ax.plot(indices/rate, section, lw=.75, color=color)
        else:
            # Peak-preserving display for long recordings.
            ax.fill_between(indices/rate, np.minimum.reduceat(section, indices-lo),
                            np.maximum.reduceat(section, indices-lo), color=color)
        ax.set_title(name, loc="left", fontsize=11, fontweight="bold")
        ax.axhline(0, color="#b0b9bf", lw=.55)
        ax.set_ylim(-limit, limit)
        ax.grid(axis="x", color="#e5e9ec")
        ax.spines[["right", "top"]].set_visible(False)
    axes[-1].set_xlim(start, end)
    axes[-1].set_xlabel("Time (s)")
    fig.supylabel("Normalized digital amplitude")
    fig.suptitle("Selective hearing: aligned waveforms", x=.08, ha="left", fontweight="bold")
    fig.tight_layout(rect=(.01, 0, 1, .96))
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dry", type=Path)
    parser.add_argument("additive", type=Path)
    parser.add_argument("combined", type=Path)
    parser.add_argument("figure", type=Path)
    parser.add_argument("--start", type=float, default=0.)
    parser.add_argument("--end", type=float)
    args = parser.parse_args()
    draw(args.dry, args.additive, args.combined, args.figure, args.start, args.end)


if __name__ == "__main__":
    main()
