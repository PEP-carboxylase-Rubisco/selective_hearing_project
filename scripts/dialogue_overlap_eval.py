"""Evaluate channel controls on real conversations and overlaps with references."""
import argparse
import csv
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aishell4_dialogue import RATE, ROOT as CACHE, SESSIONS, download, read_audio, run
from hearing.array_channels import separate
from hearing.channel_control import confusion_track, remix

HOLDOUT = "L_R003S01C02"
OUT = Path("results/dialogue_overlap_eval")
WIDTH = 32
CONDITIONS = ("original", "gain_only", "phonetic", "matched_noise")
BACKENDS = {"current_prior": {}, "stronger_prior": {"prior_weight": 4.5},
            "spatial_demix": {"spatial_demix": True}}


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def db_ratio(a, b):
    return float(20*np.log10(max(a, 1e-12)/max(b, 1e-12)))


def si_sdr(estimate, reference):
    y = estimate-np.mean(estimate)
    x = reference-np.mean(reference)
    projection = (x @ y)/(x @ x)*x
    return db_ratio(np.linalg.norm(projection), np.linalg.norm(y-projection))


def conditions(reference, tracks, target, wanted):
    track = tracks[target]
    rest = [other for person, other in tracks.items() if person != target]
    phonetic = confusion_track(track, rest)
    gain_only = remix(tracks, confuse=target, enhance=wanted, add_masker=False)
    noise = np.random.default_rng(76).standard_normal(len(phonetic))
    noise = sosfilt(butter(4, [180, 4000], fs=RATE, btype="bandpass", output="sos"), noise)
    envelope = np.sqrt(np.maximum(uniform_filter1d(phonetic**2, RATE//20), 0))
    noise *= envelope
    noise *= rms(phonetic)/max(rms(noise), 1e-12)
    np.testing.assert_allclose(rms(phonetic), rms(noise), atol=1e-12)
    return dict(zip(CONDITIONS, (reference, gain_only, gain_only+phonetic, gain_only+noise)))


def references(active, speakers, start, step, read):
    """Take one disjoint test-window solo turn per person, and align three."""
    solo = active & (active.sum(axis=0) == 1)
    clips = []
    for person, mask in zip(speakers, solo):
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        if not len(edges):
            continue
        first, last = max(zip(edges[::2], edges[1::2]), key=lambda span: span[1]-span[0])
        clips.append((last-first, person, first))
    if len(clips) < 3:
        raise ValueError("Need three exclusive test turns")
    chosen = sorted(clips, reverse=True)[:3]
    duration = min(3., min(n for n, _, _ in chosen)*step-.20)
    if duration < 1.:
        raise ValueError("Exclusive test turns are too short")
    signals = {}
    for _, person, first in chosen:
        clip = read(start+first*step+.10, duration).copy()
        ramp = np.linspace(0, 1, RATE//50)
        clip[:, :len(ramp)] *= ramp
        clip[:, -len(ramp):] *= ramp[::-1]
        signals[person] = clip*.08/max(rms(clip[0]), 1e-12)
    return signals


def score_overlap(session, regs, sources):
    mix = sum(sources.values())
    people = list(sources)
    ref = np.stack([sources[p][0] for p in people], axis=1)
    if np.linalg.cond(ref) > 10:
        raise ValueError("Overlap references must be distinguishable")
    rows = []
    for backend, options in BACKENDS.items():
        tracks = separate(mix, regs, frame_prior=True, **options)
        np.testing.assert_allclose(sum(tracks.values()), mix[0], atol=1e-8)
        for target in people:
            for wanted in people:
                if target == wanted:
                    continue
                for name, y in conditions(mix[0], tracks, target, wanted).items():
                    fit = np.linalg.lstsq(ref, y, rcond=None)[0]
                    third = next(p for p in people if p not in (target, wanted))
                    rows.append(dict(session=session, backend=backend, target=target,
                        wanted=wanted, other=third, condition=name,
                        target_projection_db=db_ratio(abs(fit[people.index(target)]), 1.),
                        wanted_projection_db=db_ratio(abs(fit[people.index(wanted)]), 1.),
                        other_projection_db=db_ratio(abs(fit[people.index(third)]), 1.),
                        residual_db=db_ratio(rms(y-ref @ fit), rms(mix[0])),
                        target_si_sdr=si_sdr(tracks[target], sources[target][0]),
                        target_si_sdri=si_sdr(tracks[target], sources[target][0])-
                            si_sdr(mix[0], sources[target][0])))
    return rows


def pcm_files(folder, variants):
    folder.mkdir(parents=True, exist_ok=True)
    peak = max(np.max(np.abs(y)) for y in variants.values())
    gain = .85/max(peak, .85)
    for label, y in variants.items():
        assert np.isfinite(y).all()
        wavfile.write(folder/f"{label}.wav", RATE, np.rint(gain*y*32767).astype("<i2"))


def evaluate(session, mix, regs, _turns, active, speakers, start, step):
    audio = download("wav", session+".flac")
    read = partial(read_audio, audio, all_microphones=True)
    sources = references(active, speakers, start, step, read)
    rows = score_overlap(session, regs, sources)

    # Keep timestamps and turn-taking intact in a separate real-conversation A/B.
    length = round(WIDTH/step)
    count = active.sum(axis=0)
    best = max(range(0, len(count)-length+1, round(1/step)),
        key=lambda i: (np.sum((active[:, i:i+length] & (count[i:i+length] == 1))
                              .sum(axis=1) >= .6/step),
                       np.count_nonzero(count[i:i+length] > 1),
                       np.count_nonzero(np.diff(active[:, i:i+length]))))
    segment = slice(best, best+length)
    hop = round(step*RATE)
    samples = slice(best*hop, (best+length)*hop)
    cut = mix[:, samples]
    unique = active[:, segment] & (count[segment] == 1)
    target, wanted = [speakers[i] for i in np.argsort(-unique.sum(axis=1), kind="stable")[:2]]
    tracks = separate(mix, regs, frame_prior=True)
    full = conditions(mix[0], tracks, target, wanted)
    variants = {name: signal[samples] for name, signal in full.items()}
    noise = variants["matched_noise"]-variants["gain_only"]
    voice = variants["phonetic"]-variants["gain_only"]
    variants["matched_noise"] = variants["gain_only"]+noise*(rms(voice)/max(rms(noise), 1e-12))
    pcm_files(OUT/"analysis"/session, full)
    pcm_files(OUT/session, variants)
    # Tagged turns are labels for measurement only. No labels enter separation.
    levels = []
    for person, lone in zip(speakers, unique):
        mask = np.repeat(lone, hop)
        if mask.sum() < .25*RATE:
            continue
        for name, signal in variants.items():
            levels.append(dict(person=person, condition=name,
                solo_seconds=round(mask.sum()/RATE, 3),
                relative_db=db_ratio(rms(signal[mask]), rms(cut[0, mask]))))
    return rows, dict(session=session, start_seconds=round(start+best*step, 3),
        analysis_start_seconds=start, analysis_duration_seconds=mix.shape[-1]/RATE,
        duration_seconds=WIDTH, target=target, wanted=wanted, speakers=speakers,
        fraction_overlap=float(np.mean(count[segment]>1)),
        fraction_silence=float(np.mean(count[segment]==0)), levels=levels,
        matched_masker_db=db_ratio(rms(voice), rms(cut[0])),
        reference_overlap_seconds=len(next(iter(sources.values()))[0])/RATE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", choices=(*SESSIONS, HOLDOUT), action="append")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, excerpts = [], []
    for session in args.session or (*SESSIONS, HOLDOUT):
        measured, excerpt = run(session, render=evaluate, all_microphones=True)
        rows.extend(measured)
        excerpts.append(excerpt)
        print(session, excerpt["start_seconds"], "overlap rows", len(measured), flush=True)
    with (OUT/"overlap.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT/"excerpts.json").write_text(json.dumps(excerpts, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
