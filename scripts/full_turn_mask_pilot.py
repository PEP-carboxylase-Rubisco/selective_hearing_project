"""Generate whole-turn replacement demos on Mandarin sentences and real meetings."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hearing.utterance_mask import scramble_turn
from stereo_channel_pilot import FS, clip

OUT = Path("results/full_turn_mask")
SEED = 763


def export(directory, original, replacement, unchanged, report):
    directory.mkdir(parents=True, exist_ok=True)
    np.testing.assert_array_equal(original[unchanged], replacement[unchanged])
    assert np.isfinite(replacement).all() and np.any(original != replacement)
    shared_gain = .90 / max(np.max(np.abs(original)), np.max(np.abs(replacement)))
    for name, wave in {"original": original, "full_turn": replacement}.items():
        file = directory / (name + ".wav")
        samples = np.rint(wave * shared_gain * 32767).astype("<i2")
        wavfile.write(file, FS, samples)
        rate, decoded = wavfile.read(file)
        assert rate == FS and np.max(np.abs(decoded)) < 30000
        np.testing.assert_array_equal(decoded, samples)
    report.update(seconds=len(original)/FS, output_gain=shared_gain, seed=SEED,
                  replaced_fraction=float(1-np.mean(unchanged)))
    (directory / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("TURN_REPORT", json.dumps(report))


def single():
    for source in sorted(Path("data/mandarin_sentences/A12").glob("*.mp3"))[1:]:
        original = clip(source)
        scrambled = scramble_turn(original, FS, np.random.default_rng(SEED))
        np.testing.assert_allclose(np.linalg.norm(scrambled), np.linalg.norm(original))
        export(OUT/"single"/source.name.split(".")[0], original, scrambled,
               np.zeros(len(original), dtype=bool), dict(source=source.name, dry_target_gain=0,
                                                       rms_difference_db=0))


def dialogue(session, mix, _regs, _turns, active, speakers, start, step):
    original = mix.mean(axis=0)
    exclusive = active & (active.sum(axis=0) == 1)
    selected = int(np.argmax(exclusive.sum(axis=1)))
    hop = round(step * FS)
    rng = np.random.default_rng(SEED)
    replacement = original.copy()
    changed = np.zeros(len(original), dtype=bool)
    intervals = []
    edges = np.flatnonzero(np.diff(np.r_[False, exclusive[selected], False]))
    for left, right in zip(edges[::2], edges[1::2]):
        left, right = int(left*hop), int(right*hop)
        if right-left < round(.120*FS):
            continue
        inside = slice(left, right)
        dry = original[inside]
        mixed = scramble_turn(dry, FS, rng)
        np.testing.assert_allclose(np.linalg.norm(mixed), np.linalg.norm(dry))
        # Only a 5 ms boundary fade touches the original target.
        fade = min(round(.005*FS), len(dry)//2)
        envelope = np.ones(len(dry))
        envelope[:fade] = np.linspace(0, 1, fade)
        envelope[-fade:] = envelope[:fade][::-1]
        replacement[inside] = envelope*mixed + (1-envelope)*dry
        changed[inside] = True
        intervals.append([left/FS, right/FS])
    assert not np.any(changed & ~np.repeat(exclusive[selected],hop))
    export(OUT/"dialogue"/session, original, replacement, ~changed,
           dict(source=session, start_s=start, target=speakers[selected],
                target_solo_seconds=float(exclusive[selected].sum()*step),
                edited_seconds=float(changed.sum()/FS), intervals=intervals,
                untouched_overlap_seconds=float((active.sum(axis=0)>1).sum()*step),
                boundary_fade_ms=5))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", choices=("single","dialogue"))
    if parser.parse_args().material == "single":
        single()
    else:
        from aishell4_dialogue import ROOT as CACHE, SESSIONS, run
        CACHE.mkdir(parents=True, exist_ok=True)
        for session in SESSIONS:
            run(session, render=dialogue)
