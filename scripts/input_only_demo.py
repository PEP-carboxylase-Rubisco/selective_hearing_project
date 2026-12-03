"""Render a single recorded WAV and write a reproducibility manifest."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from hearing import input_only_mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=float, default=0.24)
    parser.add_argument("--seed", type=int, default=23)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files")
    rate, pcm = wavfile.read(args.input)
    if pcm.ndim != 1 or pcm.dtype != np.int16:
        parser.error("Input must be a mono 16-bit PCM WAV")
    samples = pcm.astype(np.float64) / 32768
    masked = input_only_mask.mask_input(samples, rate, seconds=args.seconds, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(args.output, rate, np.rint(masked * 32768).astype(np.int16))
    records = {
        "input": args.input,
        "output": args.output,
        "algorithm": Path(input_only_mask.__file__),
        "entry_point": Path(__file__),
    }
    report = {key: {"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
              for key, path in records.items()}
    report.update(sample_rate_hz=rate, samples=len(pcm), seconds=args.seconds, seed=args.seed)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
