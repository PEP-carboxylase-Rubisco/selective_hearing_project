"""Package the six audio conditions in a self-contained HTML page."""

import argparse
import base64
import csv
import json
import subprocess
from pathlib import Path

from native_mandarin_demo import NAMES, OUT

TEMPLATE = Path("experiments/native_mandarin_demo/demo.html")


def build_page(folder):
    report = json.loads((folder/"report.json").read_text(encoding="utf-8"))
    with (folder/"asr.csv").open(encoding="utf-8-sig", newline="") as stream:
        results = list(csv.DictReader(stream))
    examples = []
    for speaker in ("single", "A", "B", "C"):
        prefix = "single" if speaker == "single" else "dialogue"
        baseline = max((r for r in results
                        if r["speaker"] == speaker and r["condition"] == prefix+"_original"),
                       key=lambda r: int(r["reference_chars"]))
        condition = prefix+("_masked" if speaker == "single" else "_"+speaker)
        result = next(r for r in results if r["speaker"] == speaker and r["condition"] == condition
                      and r["from_s"] == baseline["from_s"])
        examples.append([NAMES[condition], result["reference"], baseline["recognized"], result["recognized"]])
    audio = {}
    for name, label in NAMES.items():
        mp3 = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(folder/f"{name}.wav"),
                                       "-c:a", "libmp3lame", "-b:a", "64k", "-f", "mp3", "-"])
        audio[name] = {"label": label, "base64": base64.b64encode(mp3).decode("ascii")}
    data = json.dumps(dict(audio=audio, summary=report["summary"], examples=examples),
                      ensure_ascii=False).replace("<", "\\u003c")
    output = folder/"mandarin_mask_demo.html"
    output.write_text(TEMPLATE.read_text(encoding="utf-8").replace("__DEMO_DATA__", data),
                      encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    print(build_page(args.output))
