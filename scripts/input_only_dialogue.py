"""Render selective masking from aligned speaker tracks and annotated turns."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from hearing.input_only_mask import mask_input


def render(mix, tracks, utterances, rate, *, scramble=True):
    """Subtract only annotated target turns, then remix their input-only edits."""
    results = {}
    for speaker, track in tracks.items():
        selected = np.zeros(len(mix), dtype=bool)
        for start, end in utterances[speaker]:
            first, last = round(start * rate), round(end * rate)
            if not 0 <= first < last <= len(mix):
                raise ValueError(f"Invalid turn for {speaker}: {(start, end)}")
            selected[first:last] = True
        boundaries = np.flatnonzero(np.diff(np.r_[False, selected, False]))
        if not len(boundaries):
            raise ValueError(f"No target turns for {speaker}")
        output = mix.copy()
        for first, last in boundaries.reshape(-1, 2):
            part = track[first:last]
            edited = mask_input(part, rate) if scramble else part
            fade = min(round(.025 * rate), len(part) // 2)
            gain = np.ones(len(part))
            if fade:
                edge = np.sin(np.linspace(0, np.pi / 2, fade))**2
                gain[:fade], gain[-fade:] = edge, edge[::-1]
            output[first:last] += gain * (.22 * edited - part)
        results[speaker] = output
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    spec = json.loads(args.manifest.read_text())
    hashes = {}

    def read(name):
        path = args.manifest.parent / name
        rate, pcm = wavfile.read(path)
        if pcm.ndim != 1 or pcm.dtype != np.int16:
            raise ValueError(f"Expected mono PCM16: {path}")
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        return rate, pcm.astype(float) / 32768

    rate, mix = read(spec["mix"])
    tracks = {}
    for speaker, name in spec["tracks"].items():
        if speaker not in ("A", "B", "C"):
            raise ValueError("Use track labels A, B, C")
        track_rate, track = read(name)
        if track_rate != rate or track.shape != mix.shape:
            raise ValueError("Mix and tracks must be sample-aligned")
        tracks[speaker] = track
    if set(tracks) != {"A", "B", "C"}:
        raise ValueError("Three tracks are required")
    results = {"original": mix, **render(mix, tracks, spec["turns"], rate)}
    controls = render(mix, tracks, spec["turns"], rate, scramble=False)
    results.update({f"{speaker}_gain_only": value for speaker, value in controls.items()})
    peak = max(np.max(np.abs(value)) for value in results.values())
    gain = min(1.0, .98 / max(peak, 1e-12))
    args.output.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for speaker, value in results.items():
        path = args.output / f"{speaker}.wav"
        wavfile.write(path, rate, np.rint(value * gain * 32768).astype(np.int16))
        outputs[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = dict(target_gain=0.22, spec=spec, input_sha256=hashes, output_sha256=outputs,
                  common_gain=gain, sample_rate=rate, samples=len(mix))
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
