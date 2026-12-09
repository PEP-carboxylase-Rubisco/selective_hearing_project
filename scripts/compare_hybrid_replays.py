"""Verify aligned streaming exports and compare them at equal RMS."""
import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
from scipy.io import wavfile
from scipy.signal import welch

from scripts.score_single_sentence import edit_distance, han
from scripts.syllable_rime_demo import open_model, recognize


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_run(folder, source_rate, original):
    report = json.loads((folder / "report.json").read_text())
    delay = round(report["scheduled_delay_ms"] * source_rate / 1000)
    tracks = {}
    for name in ("01_dry", "02_additive", "03_live_simulation"):
        rate, wave = wavfile.read(folder / f"{name}.wav")
        if rate != source_rate or wave.shape != (len(original) + delay,):
            raise ValueError(f"Unexpected WAV alignment in {folder}")
        if not np.isfinite(wave).all() or np.any(wave[:delay]):
            raise ValueError(f"Invalid samples or leading buffer in {folder}")
        tracks[name] = wave[delay:].astype(float)
    dry, delta, output = tracks.values()
    np.testing.assert_array_equal(dry, original)
    np.testing.assert_allclose(dry + delta, output, rtol=0, atol=6e-8)
    return output, report


def rms(wave):
    return np.sqrt(np.mean(wave**2))


def measure(wave, rate, hop):
    freq, power = welch(wave, rate, nperseg=512)
    # Count sample-to-sample steps exactly at scheduled block boundaries
    # during audible activity, with no claim about perceived naturalness.
    positions = np.arange(hop, len(wave), hop)
    positions = positions[positions + 40 <= len(wave)]
    steps = [abs(wave[i] - wave[i-1]) / rms(wave[i-40:i+40])
             for i in positions if rms(wave[i-40:i+40]) > .08*rms(wave)]
    return dict(rms_dbfs=float(20*np.log10(rms(wave))),
                energy_above_3khz_fraction=float(power[freq >= 3000].sum()/power.sum()),
                active_boundaries=len(steps),
                seam_step_relative_to_local_rms_p95=float(np.percentile(steps, 95)) if steps else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("updated", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rate, pcm = wavfile.read(args.input)
    if rate != 16000 or pcm.dtype != np.int16 or pcm.ndim != 1 or not pcm.size:
        parser.error("Expected a 16 kHz mono PCM16 source")
    dry = pcm.astype(float) / 32768
    old, old_run = load_run(args.baseline, rate, dry)
    new, new_run = load_run(args.updated, rate, dry)
    if old_run["block_ms"] != new_run["block_ms"]:
        parser.error("Both runs must use the same block duration")
    if min(map(rms, (dry, old, new))) <= 0:
        parser.error("Cannot level match a silent signal")
    target_rms = min(rms(old), rms(new))
    model = open_model(args.model)
    reference = han(recognize(model, dry).text)
    if not reference:
        parser.error("The recognizer produced no Chinese reference characters")
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(input_sha256=sha256(args.input), model_sha256=sha256(args.model/"model.int8.onnx"),
                  platform=platform.platform(), reference=reference, reference_chars=len(reference),
                  block_ms=new_run["block_ms"], runs=dict(baseline=old_run, updated=new_run),
                  same_level={})
    for name, source in (("dry_control", dry), ("baseline", old), ("updated", new)):
        matched = np.rint(np.clip(source * target_rms / rms(source), -1., 32767/32768) * 32768).astype(np.int16)
        path = args.output / f"{name}.wav"
        wavfile.write(path, rate, matched)
        wave = matched.astype(float) / 32768
        transcript = recognize(model, wave).text
        report["same_level"][name] = dict(
            **measure(wave, rate, round(new_run["block_ms"] * rate / 1000)),
            recognized=transcript, character_edits=edit_distance(reference, han(transcript)),
            sha256=sha256(path))
    (args.output / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
