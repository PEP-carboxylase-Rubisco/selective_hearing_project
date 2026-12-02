"""Summarize Mandarin tone-bearing units from archive/aishell/lexicon.txt.

This uses the pronunciation resource already present in the repository. It
does not synthesize speech. The output is a small CSV that documents which tone
numbers occur in the lexicon and can be used to report the phonological design
of the MATLAB masker.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LEXICON = ROOT / "archive" / "aishell" / "lexicon.txt"
OUTPUT = ROOT / "data" / "mandarin_tone_inventory.csv"
TONE_PATTERN = re.compile(r"([a-zü]+)([1-5])$", re.IGNORECASE)


def main() -> None:
    if not LEXICON.exists():
        raise FileNotFoundError(f"Missing {LEXICON}")

    counts: Counter[tuple[str, str]] = Counter()
    with LEXICON.open(encoding="utf-8") as handle:
        for line in handle:
            fields = line.strip().split()
            for token in fields[1:]:
                match = TONE_PATTERN.match(token)
                if match:
                    syllable, tone = match.groups()
                    counts[(syllable.lower(), tone)] += 1

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["syllable", "tone", "count"])
        writer.writeheader()
        for (syllable, tone), count in sorted(counts.items()):
            writer.writerow({"syllable": syllable, "tone": tone, "count": count})

    tone_counts = Counter()
    for (_, tone), count in counts.items():
        tone_counts[tone] += count
    print(f"Wrote {len(counts)} syllable-tone entries to {OUTPUT}")
    print("Tone counts:", dict(sorted(tone_counts.items())))


if __name__ == "__main__":
    main()
