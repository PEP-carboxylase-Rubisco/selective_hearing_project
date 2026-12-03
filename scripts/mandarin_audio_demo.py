"""Render WAVs and metrics for phone-aware Mandarin replacement and retention."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from native_mandarin_demo import (
    CACHE, RATE, decode_mono, download, enrollment,
    measure, normalize, read_audio, recognize, references, separate, summaries, turns,
)
from hearing.mandarin_replacement import (
    band, limit, match_opening, presentation_mix, resynthesize, resynthesize_phrases, soften, syllables,
)

OUT = Path("results/mandarin_audio_short")
SESSION = "M_R003S04C01"
START, END = 1184.02, 1203.56
PEOPLE = {"A": "003-F", "B": "001-M", "C": "004-F"}
REFERENCE_MIC = 4
SINGLE_TRANSITION = (2.88, 3.04)
OPENING_PHRASES = ((0.0, 1.51), (1.51, 2.88))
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


def render_case(asr, score, variants, clips, group, destination, *, tail_reference=None):
    original = next(iter(variants.values()))
    peak = max(np.max(np.abs(x)) for x in variants.values())
    reference_level = .091 if group == "single" else .05855
    gain = min(reference_level/max(np.sqrt(np.mean(original**2)), 1e-12), .89/max(peak, 1e-12))
    waveforms = {name: np.rint(x*gain*32767).astype("<i2") for name, x in variants.items()}
    if tail_reference is not None:
        # Put the approved tail back verbatim, including its original quantization.
        rate, previous = wavfile.read(tail_reference)
        masked = waveforms["single_masked"]
        if rate != RATE or previous.dtype != np.int16 or previous.shape != masked.shape:
            raise ValueError("The approved masked reference must be the previous mono PCM WAV")
        dry = waveforms["single_original"]
        if np.array_equal(previous, dry) or np.linalg.norm(previous.astype(float)) > np.linalg.norm(dry.astype(float)):
            raise ValueError("Use the previous processed single-speaker WAV")
        start, stop = (round(t*RATE) for t in SINGLE_TRANSITION)
        fade = np.sin(np.linspace(0, np.pi/2, stop-start))**2
        masked[start:stop] = np.rint((1-fade)*masked[start:stop]+fade*previous[start:stop]).astype("<i2")
        masked[stop:] = previous[stop:]
    measure(asr, score, waveforms, clips, group, start_at=START)
    for name, wave in waveforms.items():
        wavfile.write(destination/f"{FILES.get(name, name)}.wav", RATE, wave)
    return {name: 20*float(np.log10(np.sqrt(np.mean((wave.astype(float)/32768)**2))))
            for name, wave in waveforms.items()}


def quieter_dynamics(variants, original):
    """Keep processed full-track RMS below the raw dialogue with shared playback gain."""
    ceiling = np.max(np.abs(original))*.95
    budget = np.linalg.norm(original)*10**(-.50/20)
    for name, wave in variants.items():
        if name == "dialogue_original":
            continue
        wave = limit(wave, ceiling)
        variants[name] = wave * min(1, budget/max(np.linalg.norm(wave), 1e-12))


def evaluate_boost(variants, clips, people):
    """Measure broadband and speech-presence levels on annotated near-solo turns."""
    levels = {}
    original = variants["dialogue_original"]
    original_presence = band(original, (800, 3000), "bandpass")
    for omitted in people:
        levels[omitted] = {}
        output = variants[f"dialogue_{omitted}"]
        presence = band(output, (800, 3000), "bandpass")
        for kept in people:
            spans = [slice(round((a-START)*RATE), round((b-START)*RATE))
                     for person, a, b, _ in clips if person == kept]
            def power(wave):
                return max(sum(wave[part] @ wave[part] for part in spans), 1e-20)

            levels[omitted][kept] = {
                "vs_original_db": float(10*np.log10(power(output)/power(original))),
                "presence_vs_original_db": float(10*np.log10(power(presence)/power(original_presence))),
            }
    return levels


def build(asr, output, boost_db, tail_reference=None):
    score = []
    coverage = {}
    directory = Path("data/mandarin_sentences/A11")
    original = decode_mono(directory/"A11_2.wav.mp3")
    donors = [decode_mono(directory/f"A11_{i}.wav.mp3") for i in (0, 1)]
    slots = annotations(asr, original)
    bank = [(x, annotations(asr, x)) for x in donors]
    carrier, old_units = resynthesize(original, slots, bank, 25, smooth=True)
    opening, new_units = resynthesize_phrases(original, slots, bank, OPENING_PHRASES)
    selected = [x for x in new_units if x["sample"] < SINGLE_TRANSITION[0]*RATE]
    selected.extend(x for x in old_units if x["sample"] >= SINGLE_TRANSITION[0]*RATE)
    if not selected:
        raise RuntimeError("No single-speaker replacements")
    coverage["single"] = dict(asr_slots=len(slots), replaced=selected)
    ref = normalize((directory/"A11_2.wav.trn").read_text(encoding="utf-8").splitlines()[0])
    # In the single-speaker file the selected track is the input itself.
    # Keep the sample-aligned negative original implicit: original - original is zero.
    ceiling = .63*np.max(np.abs(original))
    previous = limit(.77*soften(carrier), ceiling)
    timing = SINGLE_TRANSITION
    if tail_reference is not None:
        # Fade once, in PCM, when the approved render is supplied.
        timing = (SINGLE_TRANSITION[1], SINGLE_TRANSITION[1])
    matched = match_opening(.77*opening, previous, timing)
    single_masked = limit(matched, ceiling)
    tail = round(SINGLE_TRANSITION[1]*RATE)+round(.020*RATE)
    single_masked[tail:] = previous[tail:]
    levels = render_case(asr, score, {"single_original": original, "single_masked": single_masked},
                         [("single", 0, len(original)/RATE, ref)], "single", output,
                         tail_reference=tail_reference)

    CACHE.mkdir(parents=True, exist_ok=True)
    path = download("wav", SESSION+".flac")
    regs = enrollment(SESSION, path, people=PEOPLE, start_at=START, end_at=END)
    channels = [REFERENCE_MIC, *(i for i in range(8) if i != REFERENCE_MIC)]
    mix = read_audio(path, START, END-START, all_microphones=True)[channels]
    regs = {key: [clip[channels] for clip in parts] for key, parts in regs.items()}
    tracks = separate(mix, {key: np.concatenate(parts, axis=1) for key, parts in regs.items()},
                      frame_prior=True, prior_weight=4.5)
    np.testing.assert_allclose(sum(tracks.values()), mix[0], atol=1e-8)
    variants = {"dialogue_original": mix[0]}
    for index, (key, track) in enumerate(tracks.items()):
        others = [x for person, x in tracks.items() if person != key]
        slots = annotations(asr, track)
        bank = [(clip[0], annotations(asr, clip[0])) for clip in regs[key]]
        carrier, selected = resynthesize(track, slots, bank, 80+index, smooth=True, gentle=True)
        if not selected:
            raise RuntimeError(f"No replacements for speaker {key}")
        coverage[key] = dict(asr_slots=len(slots), replaced=selected)
        mixed, no_boost, no_carrier = presentation_mix(mix[0], track, others, carrier, boost_db)
        variants[f"dialogue_{key}"] = mixed
        variants[f"no_boost_{key}"] = no_boost
        variants[f"no_carrier_{key}"] = no_carrier
    clips = list(references(list(turns(download("TextGrid", SESSION+".TextGrid"))),
                            people=PEOPLE, start_at=START, end_at=END))
    if {person for person, *_ in clips} != PEOPLE.keys():
        raise RuntimeError("New recording needs reference speech from all three people")
    quieter_dynamics(variants, mix[0])
    levels.update(render_case(asr, score, variants, clips, "dialogue", output))
    replacement = {key: {"asr_slots": value["asr_slots"], "replaced": len(value["replaced"])}
                   for key, value in coverage.items()}
    report = dict(session=SESSION, interval=[START, END], people=PEOPLE, boost_db=boost_db,
        reference_microphone=REFERENCE_MIC, single_transition=SINGLE_TRANSITION,
        single_exact_tail=tail_reference is not None,
        cer=summaries(score), output_rms_dbfs=levels,
        turn_levels=evaluate_boost(variants, clips, PEOPLE),
        replacement=replacement)
    (output/"report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n",
                                      encoding="utf-8")
    with (output/"asr.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=score[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(score)
    edits = [dict(speaker=key, **item) for key, value in coverage.items() for item in value["replaced"]]
    with (output/"phonetic_edits.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = list(dict.fromkeys(k for item in edits for k in item))
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(edits)
    for key, value in coverage.items():
        print(key, len(value["replaced"]), "/", value["asr_slots"], "syllables replaced")
    print(json.dumps(report["turn_levels"], indent=2))
    for key, values in report["cer"].items():
        print(key, ", ".join(f"{name}: {row['edits']}/{row['chars']}" for name, row in values.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--boost-db", type=float, default=4.5)
    parser.add_argument("--single-tail", type=Path, help="Preserve the previously approved masked WAV tail")
    args = parser.parse_args()
    if not 0 <= args.boost_db <= 6:
        parser.error("--boost-db must be between 0 and 6 dB")
    import sherpa_onnx

    asr = sherpa_onnx.OfflineRecognizer.from_paraformer(
        paraformer=str(args.model_dir/"model.int8.onnx"),
        tokens=str(args.model_dir/"tokens.txt"), num_threads=2)
    args.output.mkdir(parents=True, exist_ok=True)
    build(asr, args.output, args.boost_db, args.single_tail)


if __name__ == "__main__":
    main()
