"""Evaluate rime masking with three synchronized near-microphone inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from hearing.syllable_rime import RATE
from scripts.score_single_sentence import edit_distance, han
from scripts.stream_dialogue_demo import prepare_tracks
from scripts.syllable_rime_demo import edit_track, open_model, recognize

LETTERS = "ABC"
NAMES = ("03_dialogue_original", "04_mask_A", "05_mask_B", "06_mask_C")


def db_ratio(amplitude, reference):
    return float(20*np.log10(max(amplitude, 1e-12)/max(reference, 1e-12)))


def compare_text(model, reference, **signals):
    scores = {}
    for name, signal in signals.items():
        text = recognize(model, signal).text
        scores[name] = dict(text=text, edits=edit_distance(reference, han(text)))
    return dict(reference=reference, reference_chars=len(reference), conditions=scores)


def overlap_projection(tracks, cases, overlap):
    """Fit each original waveform as a predictor on real overlapping samples."""
    design = tracks[:, overlap].T
    if len(design) < RATE//10:
        return None
    norms = np.linalg.norm(design, axis=0)
    if np.any(norms == 0):
        return None
    normalized = design / norms
    if np.linalg.cond(normalized) > 10:
        return None
    return {name: dict(zip(LETTERS, (np.linalg.lstsq(
        normalized, signal[overlap], rcond=None)[0] / norms).tolist()))
        for name, signal in cases.items()}


def evaluate(tracks, active, model):
    mix = tracks.sum(axis=0)
    active_samples = np.repeat(active, RATE//50, axis=1)
    outputs = [mix]
    evaluations = {}
    for i, target in enumerate(tracks):
        retained = tracks[np.arange(len(tracks)) != i].sum(axis=0)
        edited, audit = edit_track(model, target)
        target_overlap = active_samples[i] & (active_samples.sum(axis=0) >= 2)
        ratio = np.linalg.norm(edited) / max(np.linalg.norm(target), 1e-12)
        cases = dict(original=mix, level_only=retained + ratio*target,
                     rime_edit=retained + edited)
        outputs.append(cases["rime_edit"])
        np.testing.assert_allclose(outputs[-1] - edited, retained, atol=1e-12)
        reference = han(recognize(model, target).text)
        stem_scores = compare_text(model, reference, level_only=ratio*target, rime_edit=edited)
        evaluations[LETTERS[i]] = dict(
            rime_edits=audit, target_level_change_db=db_ratio(np.linalg.norm(edited), np.linalg.norm(target)),
            target_overlap_seconds=float(target_overlap.sum()/RATE),
            target_overlap_level_change_db=db_ratio(np.linalg.norm(edited[target_overlap]),
                                                    np.linalg.norm(target[target_overlap])),
            overlap_projection=overlap_projection(tracks, cases, target_overlap),
            isolated_target_asr_proxy=stem_scores,
            mixture_transcripts={key: recognize(model, signal).text for key, signal in cases.items()},
        )
    return outputs, evaluations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("tracks", nargs=3, type=Path)
    parser.add_argument("--start", type=float)
    args = parser.parse_args()
    try:
        tracks, activity, preparation = prepare_tracks(args.tracks, args.start)
    except ValueError as exc:
        parser.error(str(exc))
    outputs, evaluations = evaluate(tracks, activity, open_model(args.model))
    peak = max(np.max(np.abs(wave)) for wave in outputs)
    gain = min(1., .97/max(peak, 1e-12))
    args.output.mkdir(parents=True, exist_ok=True)
    output_digests = {}
    for name, wave in zip(NAMES, outputs):
        path = args.output / (name + ".wav")
        wavfile.write(path, RATE, np.rint(wave * gain * 32767).astype(np.int16))
        output_digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = dict(
        recordings=[path.name for path in args.tracks], **preparation, common_output_gain=gain,
        input_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in args.tracks},
        output_sha256=output_digests, cases=evaluations,
        asr_reference="ASR on unaltered isolated track; not independently transcribed",
        overlap_activity="Energy activity estimate; not manual overlap annotation",
        projection="Least-squares waveform coefficients; not intelligibility or source attribution",
    )
    (args.output / "dialogue_experiment.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
