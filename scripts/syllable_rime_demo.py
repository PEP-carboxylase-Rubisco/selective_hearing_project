"""Produce an aligned, per-syllable rime-editing experiment from a single WAV."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from pypinyin import Style, pinyin
from scipy.io import wavfile
import sherpa_onnx

from hearing.syllable_rime import RATE, modify
from scripts.score_single_sentence import edit_distance, han


def recognize(model, wave):
    stream = model.create_stream()
    stream.accept_waveform(RATE, wave.astype(np.float32))
    model.decode_stream(stream)
    return stream.result


def marks(result, duration):
    timed = [(float(t), token) for token, t in zip(result.tokens, result.timestamps)
             if len(token) == 1 and han(token)]
    labels = pinyin("".join(token for _, token in timed), style=Style.TONE3,
                    neutral_tone_with_five=True)
    return [(start, min(start + .31, timed[i+1][0] if i+1 < len(timed) else duration), label[0])
            for i, ((start, _), label) in enumerate(zip(timed, labels))]


def open_model(directory):
    return sherpa_onnx.OfflineRecognizer.from_paraformer(
        paraformer=str(directory / "model.int8.onnx"),
        tokens=str(directory / "tokens.txt"), num_threads=2)


def edit_track(model, wave):
    result = recognize(model, wave)
    labels = marks(result, len(wave)/RATE)
    if not labels:
        raise ValueError("The local recognizer returned no aligned Mandarin syllables")
    return modify(wave, labels, strength=1, contrast=3, measured_templates=True)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path, help="UTF-8 reference transcription")
    args = parser.parse_args()
    rate, pcm = wavfile.read(args.input)
    if rate != RATE or pcm.dtype != np.int16 or pcm.ndim != 1:
        parser.error("Expected 16 kHz mono PCM16")
    if args.input.resolve() in {(args.output / name).resolve()
                                for name in ("01_original.wav", "02_edited.wav", "03_control.wav")}:
        parser.error("Input and output must be different files")

    wave = pcm.astype(float) / 32768
    model = open_model(args.model)
    original = recognize(model, wave)
    timing = marks(original, len(wave)/RATE)
    if not timing:
        parser.error("The local recognizer returned no aligned Mandarin syllables")
    args.output.mkdir(parents=True, exist_ok=True)
    reference = han(args.reference.read_text().splitlines()[0] if args.reference else original.text)
    edited, edits = modify(wave, timing, strength=1, contrast=3, measured_templates=True)
    norm = np.linalg.norm(edited) / max(np.linalg.norm(wave), 1e-10)
    control = norm * wave
    results = {}
    for name, signal in (("01_original", wave), ("02_edited", edited), ("03_control", control)):
        filename = args.output / (name + ".wav")
        wavfile.write(filename, RATE, signal.astype(np.float32))
        text = recognize(model, signal).text
        results[name] = dict(text=text, character_edits=edit_distance(reference, han(text)),
                             sha256=hashlib.sha256(filename.read_bytes()).hexdigest())
    report = dict(reference=reference, reference_chars=len(reference),
                  reference_kind="transcription" if args.reference else "unprocessed_asr",
                  matched_level_db=20 * np.log10(max(norm, 1e-10)),
                  input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                  syllables_detected=len(timing), syllables_edited=len(edits),
                  edits=edits, outputs=results)
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(results)


if __name__ == "__main__":
    main()
