"""Run source-only Mandarin masking on one mono WAV."""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hearing.source_only_mask import source_only_mask


def to_float(audio):
    if np.issubdtype(audio.dtype, np.integer):
        return audio.astype(np.float64) / max(float(np.iinfo(audio.dtype).max), 1.0)
    return audio.astype(np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_wav", type=Path)
    parser.add_argument("output_wav", type=Path)
    parser.add_argument("--strength", type=float, default=1.15)
    parser.add_argument("--formant-warp", type=float, default=0.28)
    parser.add_argument("--temporal-warp", type=float, default=0.015,
                        help="Use only for isolated single-speaker audio; set 0 for aligned tracks")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    sample_rate, raw = wavfile.read(str(args.input_wav))
    if raw.ndim != 1:
        parser.error("This command expects one mono speaker track, not a mixture")
    source = to_float(raw)
    processed = source_only_mask(
        source, sample_rate, strength=args.strength,
        formant_warp=args.formant_warp, temporal_warp=args.temporal_warp,
        seed=args.seed,
    )
    args.output_wav.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.rint(processed*32767), -32768, 32767).astype(np.int16)
    wavfile.write(str(args.output_wav), sample_rate, pcm)
    print(
        f"saved={args.output_wav} samples={len(pcm)} "
        f"seconds={len(pcm)/sample_rate:.3f} donor_audio_used=False"
    )


if __name__ == "__main__":
    main()
