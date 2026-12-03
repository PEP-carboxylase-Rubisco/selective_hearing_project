"""Render WAVs and metrics for phone-aware Mandarin replacement and retention."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from native_mandarin_demo import (
    CACHE, END, PEOPLE, RATE, SESSION, START, decode_mono, download, enrollment,
    measure, normalize, read_audio, recognize, references, separate, summaries, turns,
)
from hearing.mandarin_replacement import control, resynthesize, syllables

OUT = Path("results/mandarin_audio_demo")
FILES = {
    "single_original": "01_single_original",
    "single_masked": "02_single_mandarin_masked",
    "dialogue_original": "03_three_person_original",
    "dialogue_A": "04_mask_A_enhance_BC",
    "dialogue_B": "05_mask_B_enhance_AC",
    "dialogue_C": "06_mask_C_enhance_AB",
}


def annotations(recognizer, wave):
    """Read character timestamps in chunks; keep only each chunk's interior."""
    marks = []
    step, pad = 8*RATE, RATE//2
    for start in range(0, len(wave), step):
        lo, hi = max(0, start-pad), min(len(wave), start+step+pad)
        chunk = wave[lo:hi]
        rms = np.sqrt(np.mean(chunk**2))
        if rms < .0003:
            continue
        result = recognize(recognizer, chunk*min(.055/rms, 12))
        for char, time in zip(result.tokens, result.timestamps):
            sample = lo+round(time*RATE)
            if start <= sample < min(start+step, len(wave)):
                marks.append((sample/RATE, char))
    if not marks:
        return []
    times, tokens = zip(*sorted(marks))
    return syllables(wave, tokens, times)


def render_case(asr, score, variants, clips, group, destination):
    original = next(iter(variants.values()))
    peak = max(np.max(np.abs(x)) for x in variants.values())
    gain = min(.091/max(np.sqrt(np.mean(original**2)), 1e-12), .89/max(peak, 1e-12))
    waveforms = {name: np.rint(x*gain*32767).astype("<i2") for name, x in variants.items()}
    measure(asr, score, waveforms, clips, group)
    for name, wave in waveforms.items():
        wavfile.write(destination/f"{FILES.get(name, name)}.wav", RATE, wave)


def evaluate_boost(variants, clips, people):
    """Measure retained-turn RMS under fair same-gain comparisons."""
    levels = {}
    for omitted in people:
        levels[omitted] = {}
        for kept in people:
            if kept == omitted:
                continue
            spans = [slice(round((a-START)*RATE), round((b-START)*RATE))
                     for person, a, b, _ in clips if person == kept]
            power = {name: sum(variant[part] @ variant[part] for part in spans)
                     for name, variant in variants.items()
                     if name in ("dialogue_original", f"dialogue_{omitted}", f"no_boost_{omitted}")}
            new = power[f"dialogue_{omitted}"]
            levels[omitted][kept] = {
                "vs_original_db": float(10*np.log10(new/power["dialogue_original"])),
                "vs_no_boost_db": float(10*np.log10(new/power[f"no_boost_{omitted}"])),
            }
    return levels


def build(asr, output, boost_db):
    score = []
    coverage = {}
    directory = Path("data/mandarin_sentences/A11")
    original = decode_mono(directory/"A11_2.wav.mp3")
    donors = [decode_mono(directory/f"A11_{i}.wav.mp3") for i in (0, 1)]
    slots = annotations(asr, original)
    carrier, selected = resynthesize(original, slots,
        [(x, annotations(asr, x)) for x in donors], 25)
    if not selected:
        raise RuntimeError("No single-speaker replacements")
    coverage["single"] = dict(asr_slots=len(slots), replaced=selected)
    ref = normalize((directory/"A11_2.wav.trn").read_text(encoding="utf-8").splitlines()[0])
    render_case(asr, score, {"single_original": original, "single_masked": .72*carrier},
                [("single", 0, len(original)/RATE, ref)], "single", output)

    CACHE.mkdir(parents=True, exist_ok=True)
    path = download("wav", SESSION+".flac")
    regs = enrollment(SESSION, path)
    mix = read_audio(path, START, END-START, all_microphones=True)
    tracks = separate(mix, {key: np.concatenate(parts, axis=1) for key, parts in regs.items()},
                      frame_prior=True, prior_weight=4.5)
    np.testing.assert_allclose(sum(tracks.values()), mix[0], atol=1e-8)
    variants = {"dialogue_original": mix[0]}
    for index, (key, track) in enumerate(tracks.items()):
        others = [x for person, x in tracks.items() if person != key]
        slots = annotations(asr, track)
        bank = [(clip[0], annotations(asr, clip[0])) for clip in regs[key]]
        carrier, selected = resynthesize(track, slots, bank, 80+index)
        if not selected:
            raise RuntimeError(f"No replacements for speaker {key}")
        coverage[key] = dict(asr_slots=len(slots), replaced=selected)
        mixed, no_boost, no_carrier = control(mix[0], track, others, carrier, boost_db=boost_db)
        variants[f"dialogue_{key}"] = mixed
        variants[f"no_boost_{key}"] = no_boost
        variants[f"no_carrier_{key}"] = no_carrier
    clips = list(references(list(turns(download("TextGrid", SESSION+".TextGrid")))))
    render_case(asr, score, variants, clips, "dialogue", output)
    replacement = {key: {"asr_slots": value["asr_slots"], "replaced": len(value["replaced"])}
                   for key, value in coverage.items()}
    report = dict(session=SESSION, interval=[START, END], people=PEOPLE, boost_db=boost_db,
        cer=summaries(score), retained_turn_rms=evaluate_boost(variants, clips, PEOPLE),
        replacement=replacement)
    (output/"report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n",
                                      encoding="utf-8")
    with (output/"asr.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=score[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(score)
    edits = [dict(speaker=key, **item) for key, value in coverage.items() for item in value["replaced"]]
    with (output/"phonetic_edits.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=edits[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(edits)
    for key, value in coverage.items():
        print(key, len(value["replaced"]), "/", value["asr_slots"], "syllables replaced")
    print(json.dumps(report["retained_turn_rms"], indent=2))
    for key, values in report["cer"].items():
        print(key, ", ".join(f"{name}: {row['edits']}/{row['chars']}" for name, row in values.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--boost-db", type=float, default=3.)
    args = parser.parse_args()
    if not 0 <= args.boost_db <= 6:
        parser.error("--boost-db must be between 0 and 6 dB")
    import sherpa_onnx

    asr = sherpa_onnx.OfflineRecognizer.from_paraformer(
        paraformer=str(args.model_dir/"model.int8.onnx"),
        tokens=str(args.model_dir/"tokens.txt"), num_threads=2)
    args.output.mkdir(parents=True, exist_ok=True)
    build(asr, args.output, args.boost_db)


if __name__ == "__main__":
    main()
