"""Download a reproducible Mandarin subset for this project."""
from pathlib import Path
import argparse, csv
import soundfile as sf
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "mandarin"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--speakers", type=int, default=8)
    parser.add_argument("--utterances", type=int, default=20)
    args = parser.parse_args()
    ds = load_dataset("AISHELL/AISHELL-1", split="train", streaming=True)
    counts = {}
    rows = []
    for ex in ds:
        speaker = str(ex.get("speaker_id") or ex.get("speaker"))
        if speaker in counts and counts[speaker] >= args.utterances:
            continue
        if speaker not in counts and len(counts) >= args.speakers:
            continue
        counts[speaker] = counts.get(speaker, 0) + 1
        folder = OUT / "aishell1" / speaker
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{counts[speaker]:04d}.wav"
        audio = ex["audio"]
        sf.write(path, audio["array"], audio["sampling_rate"], subtype="PCM_16")
        rows.append({"dataset":"AISHELL-1","speaker_id":speaker,"path":str(path.relative_to(ROOT)),"text":ex.get("text","")})
        if len(counts) == args.speakers and all(v >= args.utterances for v in counts.values()):
            break
    manifest = OUT / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset","speaker_id","path","text"])
        writer.writeheader(); writer.writerows(rows)
    print(f"saved {len(rows)} audio files")
    print(f"manifest: {manifest}")

if __name__ == "__main__":
    main()
