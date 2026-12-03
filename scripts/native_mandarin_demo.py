"""Render and score the single-speaker and three-speaker Mandarin demo."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aishell4_dialogue import ROOT as CACHE, download, read_audio
from hearing.array_channels import separate
from hearing.native_mandarin import RATE, replace, suppress, syllable_units
from score_dialogue_cer import distance, normalize, turns

OUT = Path("results/native_mandarin_demo")
SESSION = "L_R004S02C01"
START, END = 454.70, 492.39
PEOPLE = {"A": "005-F", "B": "001-M", "C": "002-M"}
NAMES = {
    "single_original": "单人 · 原句",
    "single_masked": "单人 · 普通话重组",
    "dialogue_original": "三人 · 原声",
    "dialogue_A": "三人 · 掩蔽 A",
    "dialogue_B": "三人 · 掩蔽 B",
    "dialogue_C": "三人 · 掩蔽 C",
}


def recognize(asr, wave):
    stream = asr.create_stream()
    stream.accept_waveform(RATE, wave.astype("float32"))
    asr.decode_stream(stream)
    return stream.result


def decode_mono(path):
    data = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path),
                                    "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"])
    return np.frombuffer(data, "<f4").astype(float)


def build_banks(asr, recordings):
    banks = []
    for wave in recordings:
        result = recognize(asr, wave)
        banks.append(syllable_units(wave, result.timestamps, result.tokens))
    return banks


def enrollment(session, path, *, people=PEOPLE, start_at=START, end_at=END):
    lines = download("TextGrid", session+".rttm").read_text(encoding="utf-8")
    fields = [row.split() for row in lines.splitlines() if row.startswith("SPEAKER ")]
    timeline = sorted((float(f[3]), float(f[3])+float(f[4]), f[7]) for f in fields)
    chosen = {}
    for key, person in people.items():
        candidates = []
        for start, end, speaker in timeline:
            if speaker != person or end-start < 1.4 or (start < end_at+2 and end > start_at-2):
                continue
            if any(sp != person and min(end, b)-max(start, a) > .025 for a, b, sp in timeline):
                continue
            candidates.append((abs((start+end)/2-(start_at+end_at)/2), start, end))
        clips = [read_audio(path, start+.12, min(end-start-.24, 4.5), all_microphones=True)
                 for _, start, end in sorted(candidates)[:5]]
        if not clips:
            raise RuntimeError(f"No isolated enrollment found for {person}")
        chosen[key] = clips
    return chosen


def references(spans, *, people=PEOPLE, start_at=START, end_at=END, max_overlap=.020):
    labels = {v: k for k, v in people.items()}
    for start, end, person, text in sorted(spans):
        if not (start_at <= start < end <= end_at and person in labels and len(text) >= 4):
            continue
        overlap = max((min(end, b)-max(start, a) for a, b, speaker, _ in spans
                       if speaker != person), default=0)
        if overlap <= max_overlap:
            yield labels[person], start, end, text


def pcm(conditions):
    reference = next(iter(conditions.values()))
    peak = max(np.max(np.abs(x)) for x in conditions.values())
    original_rms = np.sqrt(np.mean(reference**2))
    # Match the two original takes for projection, then apply one gain per group.
    gain = min(10**(-22/20)/max(original_rms, 1e-12), .88/max(peak, 1e-12))
    return {k: np.rint(v*gain*32767).astype("<i2") for k, v in conditions.items()}


def measure(asr, score, variants, clips, group, *, start_at=START):
    for key, start, end, reference in clips:
        t0 = 0 if group == "single" else start_at
        part = slice(round((start-t0)*RATE), round((end-t0)*RATE))
        for name, wave in variants.items():
            predicted = normalize(recognize(asr, wave[part].astype(float)/32768).text)
            score.append(dict(group=group, speaker=key, from_s=round(start-t0, 3),
                to_s=round(end-t0, 3), condition=name, reference=reference,
                recognized=predicted, reference_chars=len(reference),
                edits=distance(reference, predicted)))


def single(asr, score):
    directory = Path("data/mandarin_sentences/A11")
    wave = decode_mono(directory/"A11_2.wav.mp3")
    banks = build_banks(asr, [decode_mono(directory/f"A11_{i}.wav.mp3") for i in (0, 1)])
    masked = replace(wave, wave, [], banks, seed=17)
    conditions = pcm({"single_original": wave, "single_masked": masked})
    reference = normalize((directory/"A11_2.wav.trn").read_text(encoding="utf-8").splitlines()[0])
    measure(asr, score, conditions, [("single", 0, len(wave)/RATE, reference)], "single")
    return conditions, sum(map(len, banks))


def dialogue(asr, score, prior_weight, dominance_gain):
    path = download("wav", SESSION+".flac")
    registration = enrollment(SESSION, path)
    banks = {key: build_banks(asr, [x[0] for x in clips]) for key, clips in registration.items()}
    mix = read_audio(path, START, END-START, all_microphones=True)
    tracks = separate(mix, {key: np.concatenate(v, axis=1) for key, v in registration.items()},
                      frame_prior=True, prior_weight=prior_weight)
    np.testing.assert_allclose(sum(tracks.values()), mix[0], atol=1e-8)
    all_variants = {"dialogue_original": mix[0]}
    for index, (key, track) in enumerate(tracks.items()):
        others = [value for speaker, value in tracks.items() if speaker != key]
        all_variants[f"dialogue_{key}"] = replace(
            mix[0], track, others, banks[key], seed=44+index, dominance_gain=dominance_gain)
        all_variants[f"attenuate_{key}"] = suppress(
            mix[0], track, others, dominance_gain=dominance_gain)[0]
    variants = pcm(all_variants)
    spans = list(turns(download("TextGrid", SESSION+".TextGrid")))
    clips = list(references(spans))
    if {c[0] for c in clips} != PEOPLE.keys():
        raise RuntimeError("All three people must have scored anchor turns")
    measure(asr, score, variants, clips, "dialogue")
    activity = np.zeros((len(PEOPLE), mix.shape[-1]), dtype=bool)
    for a, b, person, _ in spans:
        if person in PEOPLE.values() and a < END and b > START:
            i = list(PEOPLE.values()).index(person)
            activity[i, max(0, round((a-START)*RATE)):round((b-START)*RATE)] = True
    overlap = float(np.mean(activity.sum(axis=0) >= 2))
    return variants, {k: sum(map(len, v)) for k, v in banks.items()}, overlap


def summaries(rows):
    matrix = {}
    for row in rows:
        table = matrix.setdefault(row["speaker"], {})
        cell = table.setdefault(row["condition"], {"edits": 0, "chars": 0, "turns": 0})
        cell["edits"] += row["edits"]
        cell["chars"] += row["reference_chars"]
        cell["turns"] += 1
    return matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--prior-weight", type=float, default=4.5)
    parser.add_argument("--dominance-gain", type=float, default=.45)
    args = parser.parse_args()
    import sherpa_onnx

    asr = sherpa_onnx.OfflineRecognizer.from_paraformer(
        paraformer=str(args.model_dir/"model.int8.onnx"),
        tokens=str(args.model_dir/"tokens.txt"), num_threads=2)
    score = []
    clips, single_units = single(asr, score)
    CACHE.mkdir(parents=True, exist_ok=True)
    variants, banks, overlap = dialogue(asr, score, args.prior_weight, args.dominance_gain)
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, wave in (clips | variants).items():
        wavfile.write(args.output/f"{filename}.wav", RATE, wave)
    with (args.output/"asr.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=score[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(score)
    report = dict(session=SESSION, start=START, end=END, speakers=PEOPLE, single_units=single_units,
        enrollment_units=banks, annotated_overlap=overlap, prior_weight=args.prior_weight,
        dominance_gain=args.dominance_gain, summary=summaries(score))
    (args.output/"report.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    for person, cells in report["summary"].items():
        print(person, " ".join(f"{key}:{v['edits']}/{v['chars']}" for key, v in cells.items()))


if __name__ == "__main__":
    main()
