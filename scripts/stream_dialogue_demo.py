"""Compare selective streaming replacement on three synchronous near-mic tracks."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d

from hearing.stream_mask import ArticulationMask, ProsodyMask, RimeMask


def render(tracks, rate, processor=ProsodyMask):
    """Process each target separately, compensating for digital buffer latency."""
    outputs = [tracks.sum(axis=0)]
    for target in tracks:
        model = processor(rate)
        pad = (-len(target)) % model.hop
        padded = np.pad(target, (0, pad + model.lookahead))
        chunks = []
        for block in padded.reshape(-1, model.hop):
            original, additive = model.push(block)
            chunks.append(original + additive)
        replacement = np.concatenate(chunks)[model.lookahead:][:len(target)]
        outputs.append(outputs[0] - target + replacement)
    return outputs


def prepare_tracks(paths, start_seconds=None):
    """Align, level-match and gate the same 25 s window in three inputs."""
    rate = 16000
    hop = rate // 50
    files = [wavfile.read(p, mmap=True) for p in paths]
    if any(r != rate or x.ndim != 1 or x.dtype != np.int16 for r, x in files):
        raise ValueError("Expected three synchronous 16 kHz mono PCM16 tracks")
    count = min(len(x) for _, x in files) // hop
    track = np.stack([x[:count*hop] / 32768.0 for _, x in files])
    energy = (track.reshape(3, count, hop)**2).mean(axis=2)
    level = np.sqrt(uniform_filter1d(energy, 7, axis=1))
    foreground = np.maximum(np.percentile(level, 96, axis=1), 1e-5)
    relative = level / foreground[:, None]
    active = (relative > .16) & (relative > .33 * relative.max(axis=0))
    width = 1250  # 25 seconds
    if count < width:
        raise ValueError("Tracks must contain at least 25 seconds")
    if start_seconds is None:
        def score(i):
            current = active[:, i:i+width]
            times = current.sum(axis=1)
            overlap = np.count_nonzero(current.sum(axis=0) >= 2)
            pauses = np.count_nonzero(current.sum(axis=0) == 0)
            return min(times) - .36 * np.ptp(times) + .24 * min(overlap, 100) + .13 * min(pauses, 120)
        start = max(range(0, count-width+1, 25), key=score)
    else:
        start = round(start_seconds * rate / hop)
    if not 0 <= start <= count-width:
        raise ValueError("Window extends beyond available audio")
    stop = start + width
    piece = track[:, start*hop:stop*hop].copy()
    active_local = active[:, start:stop]
    gains = []
    for i, row in enumerate(piece):
        sample_gate = np.repeat(active_local[i], hop)
        rms = np.sqrt(np.mean(row[sample_gate]**2)) if sample_gate.any() else 0
        gain = .085 / max(rms, 1e-5)
        gains.append(float(gain))
        # Reduce inactive-microphone bleed; retain a small room bed.
        row *= gain * (.025 + .975 * uniform_filter1d(sample_gate.astype(float), 1280))
    return piece, active_local, dict(
        start_seconds=start/50, duration_seconds=width/50,
        activity_seconds=(active_local.sum(axis=1)/50).tolist(),
        overlap_seconds=float(np.count_nonzero(active_local.sum(axis=0)>1)/50),
        gain_per_channel=gains)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("tracks", nargs=3, type=Path)
    parser.add_argument("--start", type=float)
    parser.add_argument("--mode", choices=("prosody", "rime", "articulation", "syllable-rime"), default="prosody")
    parser.add_argument("--alignment-model", type=Path)

    args = parser.parse_args()
    if args.mode == "syllable-rime" and args.alignment_model is None:
        parser.error("--alignment-model is required in syllable-rime mode")
    try:
        piece, active_local, preparation = prepare_tracks(args.tracks, args.start)
    except ValueError as exc:
        parser.error(str(exc))
    rate = 16000
    audits = {}
    if args.mode == "syllable-rime":
        from scripts.syllable_rime_demo import open_model, edit_track
        recognizer = open_model(args.alignment_model)
        outputs = [piece.sum(axis=0)]
        for name, target in zip("ABC", piece):
            edited, audit = edit_track(recognizer, target)
            outputs.append(outputs[0] - target + edited)
            audits[name] = audit
    else:
        processor = {"prosody": ProsodyMask, "rime": RimeMask,
                     "articulation": ArticulationMask}[args.mode]
        outputs = render(piece, rate, processor)
    common_gain = min(1., .97 / max(np.max(np.abs(y)) for y in outputs))
    args.output.mkdir(parents=True, exist_ok=True)
    names = ("03_dialogue_original", "04_mask_A", "05_mask_B", "06_mask_C")
    for name, wave in zip(names, outputs):
        wavfile.write(args.output / (name + ".wav"), rate,
                      np.rint(wave * common_gain * 32767).astype(np.int16))
    report = dict(mode=args.mode, files=[p.name for p in args.tracks],
                  near_mic_mix=True, common_gain=common_gain, **preparation)
    if audits:
        report["syllable_edits"] = audits
    (args.output / "dialogue_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
