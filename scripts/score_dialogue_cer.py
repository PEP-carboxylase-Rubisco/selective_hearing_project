"""Score actual dialogue excerpts against their exclusive Mandarin turns."""
import argparse
import csv
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from aishell4_dialogue import RATE, ROOT as CACHE, download
from dialogue_overlap_eval import CONDITIONS, OUT

INTERVAL = re.compile(
    r'intervals \[\d+\]:\s+xmin = ([\d.]+)\s+xmax = ([\d.]+)\s+text = "((?:[^"]|"")*)"'
)


def normalize(text):
    text = re.sub(r"<[^>]*>|\[[^\]]*\]", "", text)
    return "".join(c for c in text if unicodedata.name(c, "").startswith("CJK UNIFIED IDEOGRAPH"))


def turns(path):
    for item in re.split(r"\n\s*item \[\d+\]:", path.read_text(encoding="utf-8-sig"))[1:]:
        name = re.search(r'name = "([^"]+)"', item).group(1)
        for start, end, text in INTERVAL.findall(item):
            if text.strip():
                yield float(start), float(end), name, normalize(text)


def distance(reference, prediction):
    previous = list(range(len(prediction)+1))
    for i, x in enumerate(reference, 1):
        current = [i]
        for j, y in enumerate(prediction, 1):
            current.append(min(current[-1]+1, previous[j]+1, previous[j-1]+(x != y)))
        previous = current
    return previous[-1]


def score(excerpt, recognizer):
    session = excerpt["session"]
    spans = list(turns(download("TextGrid", session+".TextGrid")))
    first = excerpt["analysis_start_seconds"]
    last = first+excerpt["analysis_duration_seconds"]
    conditions = {name: wavfile.read(OUT/"analysis"/session/f"{name}.wav")[1].astype("float32")/32768
                  for name in CONDITIONS}
    for start, end, person, reference in spans:
        if (not first <= start < end <= last or len(reference) < 4
                or person not in excerpt["speakers"] or not .60 <= end-start <= 12.):
            continue
        if any(other != person and min(end, b)-max(start, a) > .02
               for a, b, other, _ in spans):
            continue
        part = slice(round((start-first)*RATE), round((end-first)*RATE))
        role = ("target" if person == excerpt["target"]
                else "wanted" if person == excerpt["wanted"] else "other")
        for name, signal in conditions.items():
            stream = recognizer.create_stream()
            stream.accept_waveform(RATE, signal[part])
            recognizer.decode_stream(stream)
            prediction = normalize(stream.result.text)
            yield dict(session=session, speaker=person, role=role, start_s=start, end_s=end,
                condition=name, reference_chars=len(reference),
                edit_errors=distance(reference, prediction))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    import sherpa_onnx

    model = args.model_dir
    recognizer = sherpa_onnx.OfflineRecognizer.from_paraformer(
        paraformer=str(model/"model.int8.onnx"), tokens=str(model/"tokens.txt"), num_threads=2)
    CACHE.mkdir(parents=True, exist_ok=True)
    excerpts = json.loads((OUT/"excerpts.json").read_text(encoding="utf-8"))
    rows = [row for excerpt in excerpts for row in score(excerpt, recognizer)]
    if not rows:
        raise RuntimeError("No fully contained, non-overlapping Mandarin turns")
    with (OUT/"cer.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows)//len(CONDITIONS), "exclusive turns scored")


if __name__ == "__main__":
    main()
