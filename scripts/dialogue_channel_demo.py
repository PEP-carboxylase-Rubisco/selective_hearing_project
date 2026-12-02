"""Render a controllable offline AISHELL-4 conversation demo."""
import base64
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aishell4_dialogue import RATE, ROOT as CACHE, SESSIONS, run
from hearing.array_channels import separate
from hearing.channel_control import BOOST, CONCEAL, confusion_track, remix

OUT = Path("results/dialogue_channel_demo")
TEMPLATE = Path("experiments/channel_control/demo.html")


def encode(x):
    stream = io.BytesIO()
    assert np.isfinite(x).all() and np.max(abs(x)) < 1
    wavfile.write(stream,RATE,np.rint(x*32767).astype("<i2"))
    return base64.b64encode(stream.getvalue()).decode("ascii")


def level(x):
    return np.sum(x*x)


def db_ratio(a,b):
    return float(10*np.log10((a+1e-12)/(b+1e-12)))


def evaluate(session, variants, original, active, speakers, hop):
    count = active.sum(axis=0)
    summary = []
    for index, key in enumerate(speakers):
        solo = np.repeat(active[index] & (count==1),hop)
        if not solo.any():
            continue
        for label,tracks in variants.items():
            track_total = sum(level(track[solo]) for track in tracks.values())
            focus = remix(tracks,enhance=key)
            suppressed = remix(tracks,confuse=key)
            for other in [None,*[p for p in speakers if p!=key]]:
                mask = solo if other is None else np.repeat(
                    active[speakers.index(other)] & (count==1),hop)
                if not mask.any():
                    continue
                # Relative to a common physical reference, mic 0.
                summary.append(dict(session=session,backend=label,selected=key,
                    evaluated=other or key,solo_sec=float(mask.sum()/RATE),
                    assigned_power_fraction=float(level(tracks[key][solo])/max(track_total,1e-12)),
                    suppress_level_db=db_ratio(level(suppressed[mask]),level(original[mask])),
                    boost_level_db=db_ratio(level(focus[mask]),level(original[mask]))))
    return summary


def render(session,mix,regs,_turns,active,speakers,start,step):
    original = mix[0]
    two = separate(mix[[0,4]],{key:x[[0,4]] for key,x in regs.items()})
    full = separate(mix,regs)
    combined = separate(mix,regs,frame_prior=True)
    variants = {"two_mics":two,"eight_mics":full,"eight_with_prior":combined}
    for tracks in variants.values():
        np.testing.assert_allclose(sum(tracks.values()),original,atol=1e-8)
    hop = round(step*RATE)
    score = evaluate(session,variants,original,active,speakers,hop)
    width = round(32/step)
    count = active.sum(axis=0)
    best = None
    for start_frame in range(0,active.shape[1]-width+1,round(1/step)):
        sl = slice(start_frame,start_frame+width)
        solo = (active[:,sl] & (count[sl]==1)).sum(axis=1)
        turns = np.count_nonzero(np.diff(active[:,sl],axis=1))
        quality = ((solo >= round(.6/step)).sum(),turns)
        if best is None or quality>best[0]:
            best = (quality,start_frame,solo)
    _,first,solo_lengths = best
    window = slice(first*hop,(first+width)*hop)
    tracks = {p:x[window] for p,x in combined.items()}
    raw = original[window]
    beds = {p:confusion_track(x,[v for q,v in tracks.items() if q!=p])
            for p,x in tracks.items()}
    for p,bed in beds.items():
        actual = remix(tracks,confuse=p)
        np.testing.assert_allclose(actual-(raw-CONCEAL*tracks[p]),bed,atol=1e-8)
    # Offer participants with enough labeled speaking time in the demo.
    controls = [p for p,d in zip(speakers,solo_lengths) if d>=round(.6/step)]
    if len(controls)<3:
        raise ValueError("Demo requires turns from at least three participants")
    # Reserve shared headroom across all selectable mode pairs.
    peak = np.max(abs(raw))
    for suppressed in [None,*controls]:
        for enhanced in [None,*controls]:
            if suppressed is not None and suppressed==enhanced:
                continue
            test = raw.copy()
            if suppressed is not None:
                test -= CONCEAL*tracks[suppressed]
            if enhanced is not None:
                test += BOOST*tracks[enhanced]
            peak = max(peak,np.max(abs(test)))
            if suppressed is not None:
                peak = max(peak,np.max(abs(test+beds[suppressed])))
    gain = .85/peak
    body = {"original":encode(gain*raw),
            "tracks":{p:encode(gain*tracks[p]) for p in controls},
            "beds":{p:encode(gain*beds[p]) for p in controls},
            "speakers":controls,"start_seconds":start+first*step,
            "conceal_gain":CONCEAL,"boost_gain":BOOST}
    # Keep standalone WAV fallbacks as well as the interactive version.
    choices = controls[:2]
    for name,signal in {"original":raw,"controlled":remix(tracks,confuse=choices[0],
                                                          enhance=choices[1])}.items():
        wavfile.write(OUT/f"{session}_{name}.wav",RATE,np.rint(signal*gain*32767).astype("<i2"))
    print("CHANNEL_REPORT",json.dumps({"session":session,"speakers":controls,
          "excerpt_start":body["start_seconds"],"seconds":len(raw)/RATE,
          "fallback_confuse":choices[0],"fallback_enhance":choices[1],
          "solo_scores":score}))
    return body,score


def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    payload, rows = {}, []
    for session in SESSIONS:
        body,measurements = run(session,render=render,all_microphones=True)
        payload[session] = body
        rows.extend(measurements)
    (OUT/"mandarin_channels.html").write_text(TEMPLATE.read_text(encoding="utf-8").replace(
        "__DEMO_AUDIO__",json.dumps(payload)),encoding="utf-8")
    with (OUT/"solo_levels.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
