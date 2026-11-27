"""Download a reproducible Mandarin speech subset.

The complete AISHELL-1 corpus is several gigabytes. This script downloads only
the requested speakers and utterances into data/mandarin, then writes a manifest
that MATLAB and Python can use. The audio is intentionally kept outside Git
history through .gitignore.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile as sf
from datasets import load_dataset


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "mandarin"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="AISHELL/AISHELL-1")
    parser.add_argument("--split", default="train")
    parser.add_argument("--speakers", type=int, default=8)
    parser.add_argument("--utterances", type=int, default=20)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=0.0,
        help="Stop after this many downloaded audio seconds. 0 means no limit.",
    )
    return parser.parse_args()


def get_speaker(example: dict) -> str:
    value = example.get("speaker_id") or example.get("speaker")
    if value is None:
        raise KeyError("The selected dataset does not expose speaker_id/speaker.")
    return str(value)


def decode_audio(audio: object) -> tuple[np.ndarray, int]:
    """Support both older dict-style and newer AudioDecoder objects."""
    if isinstance(audio, dict):
        samples = audio.get("array")
        sample_rate = audio.get("sampling_rate")
        if samples is not None and sample_rate is not None:
            return np.asarray(samples, dtype=np.float32), int(sample_rate)

    if hasattr(audio, "get_all_samples"):
        decoded = audio.get_all_samples()
        samples = np.asarray(decoded.samples, dtype=np.float32)
        return samples, int(decoded.sample_rate)

    if hasattr(audio, "get_samples"):
        decoded = audio.get_samples()
        samples = np.asarray(decoded.samples, dtype=np.float32)
        return samples, int(decoded.sample_rate)

    raise TypeError("Unsupported audio representation returned by datasets.")


def main() -> None:
    args = parse_args()
    if args.speakers < 1 or args.utterances < 1:
        raise ValueError("--speakers and --utterances must be positive")

    args.output.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(args.dataset, split=args.split, streaming=True)
    counts: dict[str, int] = {}
    rows: list[dict[str, object]] = []
    total_seconds = 0.0

    for example in dataset:
        speaker = get_speaker(example)
        if speaker not in counts and len(counts) >= args.speakers:
            continue
        if counts.get(speaker, 0) >= args.utterances:
            continue

        samples, sample_rate = decode_audio(example["audio"])
        if samples.ndim > 1:
            samples = samples.mean(axis=1)

        index = counts.get(speaker, 0) + 1
        speaker_dir = args.output / "aishell1" / speaker
        speaker_dir.mkdir(parents=True, exist_ok=True)
        wav_path = speaker_dir / f"{index:04d}.wav"
        sf.write(wav_path, samples, sample_rate, subtype="PCM_16")

        duration = len(samples) / sample_rate
        rows.append(
            {
                "dataset": args.dataset,
                "split": args.split,
                "speaker_id": speaker,
                "path": str(wav_path.relative_to(ROOT)),
                "text": str(example.get("text", "")),
                "sample_rate": sample_rate,
                "duration_sec": round(duration, 4),
            }
        )
        counts[speaker] = index
        total_seconds += duration

        complete = len(counts) == args.speakers and all(
            count >= args.utterances for count in counts.values()
        )
        reached_limit = args.max_seconds > 0 and total_seconds >= args.max_seconds
        if complete or reached_limit:
            break

    manifest = args.output / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "dataset",
                "split",
                "speaker_id",
                "path",
                "text",
                "sample_rate",
                "duration_sec",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} WAV files from {len(counts)} speakers")
    print(f"Total audio: {total_seconds / 60:.2f} minutes")
    print(f"Manifest: {manifest}")


if __name__ == "__main__":
    main()
