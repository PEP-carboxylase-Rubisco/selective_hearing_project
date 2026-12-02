"""Summarize Mandarin tone-bearing units from the OpenSLR AISHELL lexicon.

The lexicon is fetched and cached locally. The output is a CSV that documents which tone
numbers occur in the lexicon and can be used to report the phonological design
of the MATLAB masker.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
import tarfile
from collections import Counter
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[2]
LEXICON = ROOT / "data" / "mandarin" / "lexicon.txt"
RESOURCE_URL = "https://www.openslr.org/resources/33/resource_aishell.tgz"
LEXICON_SHA256 = "a01567fb7d0255164f7f97998cf1616ea40b30f1b3bccfd958df1a09e32f404c"
OUTPUT = ROOT / "data" / "mandarin_tone_inventory.csv"
TONE_PATTERN = re.compile(r"([a-zü]+)([1-5])$", re.IGNORECASE)


def lexicon_text() -> str:
    if not LEXICON.exists():
        with urlopen(RESOURCE_URL, timeout=60) as response:
            archive = io.BytesIO(response.read())
        with tarfile.open(fileobj=archive, mode="r:gz") as tar:
            with tar.extractfile("resource_aishell/lexicon.txt") as source:
                data = source.read()
    else:
        data = LEXICON.read_bytes()
    if hashlib.sha256(data).hexdigest() != LEXICON_SHA256:
        raise ValueError(f"AISHELL lexicon checksum mismatch: {LEXICON}")
    if not LEXICON.exists():
        LEXICON.parent.mkdir(parents=True, exist_ok=True)
        pending = LEXICON.with_suffix(".partial")
        pending.write_bytes(data)
        pending.replace(LEXICON)
    return data.decode("utf-8")


def main() -> None:
    counts: Counter[tuple[str, str]] = Counter()
    for line in lexicon_text().splitlines():
        fields = line.split()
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
