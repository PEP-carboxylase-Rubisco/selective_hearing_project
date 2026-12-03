"""Replay a 16 kHz PCM recording into the live algorithm one block at a time."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from hearing.stream_mask import ArticulationMask, ProsodyMask, RimeMask, SpeechMask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("prosody", "spectral", "rime", "articulation"), default="prosody")
    args = parser.parse_args()
    rate, pcm = wavfile.read(args.input)
    if pcm.dtype != np.int16 or pcm.ndim != 1 or not pcm.size:
        parser.error("Expected a non-empty 16 kHz mono PCM16 WAV")
    processor = {"prosody": ProsodyMask, "spectral": SpeechMask, "rime": RimeMask, "articulation": ArticulationMask}[args.mode](rate)
    pad = (-len(pcm)) % processor.hop
    stream = np.pad(pcm.astype(float) / 32768, (0, pad + processor.lookahead))
    outputs = [processor.push(block) for block in stream.reshape(-1, processor.hop)]
    reference, added = (np.concatenate(values) for values in zip(*outputs))
    np.testing.assert_array_equal(reference[processor.lookahead:][:len(pcm)], pcm / 32768)
    mixed = reference + added
    matched = reference * (np.linalg.norm(mixed) / max(np.linalg.norm(reference), 1e-12))
    signals = {"01_delayed_input": reference, "02_additive_signal": added,
               "03_sum": mixed, "04_level_matched_control": matched}
    args.output.mkdir(parents=True, exist_ok=True)
    # Float WAV preserves the sum without clipping or independent gains.
    for name, signal in signals.items():
        wavfile.write(args.output / f"{name}.wav", rate, signal.astype(np.float32))
    report = dict(mode=args.mode, input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                  lookahead_ms=1000 * processor.lookahead / rate,
                  hop_ms=1000 * processor.hop / rate,
                  output_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted(args.output.glob("0[1-4]_*.wav"))},
                  level_db={k: float(20 * np.log10(max(1e-12, np.sqrt(np.mean(v*v)))))
                            for k, v in signals.items()})
    (args.output / "stream_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
