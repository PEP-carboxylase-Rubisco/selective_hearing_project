"""Render transcript-guided controls on long Mandarin sentences and real meetings."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import distance_transform_edt

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from hearing.syllable_mask import RATE, render_mask, sentence_events
from stereo_channel_pilot import clip

ROOT = Path("results/continuous_competitor")
TARGET_GAIN = .35
MASK_RATIO = .60
DUTY = .22


def write_outputs(directory, original, attenuation, same, rival, events, allowed, **meta):
    directory.mkdir(parents=True,exist_ok=True)
    assert events and np.any(same != rival)
    assert not np.any(same[~allowed]) and not np.any(rival[~allowed])
    np.testing.assert_allclose(np.linalg.norm(same),np.linalg.norm(rival),rtol=1e-10)
    variants = {"original": original, "attenuation": attenuation,
                "same_tone": attenuation+same, "competitor": attenuation+rival,
                "competitor_only": rival}
    gain = .92/max(np.max(abs(y)) for y in variants.values())
    for label,signal in variants.items():
        if not np.isfinite(signal).all():
            raise ValueError("Nonfinite render")
        path = directory/(label+".wav")
        wavfile.write(path,RATE,np.rint(signal*gain*32767).astype("<i2"))
        rate,pcm = wavfile.read(path)
        assert rate==RATE and pcm.shape==original.shape and np.max(abs(pcm))<31000
    with (directory/"events.csv").open("w",newline="",encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["start_s","end_s","pinyin","rival_tone","pitch_hz"])
        writer.writerows((a/RATE,b/RATE,token,tone,pitch) for a,b,token,tone,pitch in events)
    total = sum(end-start for start,end,*_ in events)
    report = dict(**meta,seconds=len(original)/RATE,events=len(events),
                  masked_seconds=total/RATE,duty_total=total/len(original),
                  gain=gain,local_smr_db=float(-20*np.log10(MASK_RATIO)),
                  full_mix_masker_db=float(20*np.log10(np.linalg.norm(rival)/np.linalg.norm(original))))
    (directory/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("CONTINUOUS_REPORT "+json.dumps(report))


def single():
    for recording in sorted(Path("data/mandarin_sentences/A12").glob("*.mp3"))[1:]:
        voice = clip(recording)
        labels = recording.with_suffix(".trn").read_text(encoding="utf-8").splitlines()
        allowed = np.ones(len(voice),dtype=bool)
        same,rival,events = render_mask(voice,sentence_events(voice,labels[1].split()),allowed,
                                         target_gain=TARGET_GAIN,ratio=MASK_RATIO,duty=DUTY)
        write_outputs(ROOT/"single"/recording.name.split(".")[0],voice,TARGET_GAIN*voice,
                      same,rival,events,allowed,source=recording.name,transcript=labels[0])


def intervals(path):
    """Read speaker, times, and text from AISHELL-4 long TextGrid tiers."""
    source = path.read_text(encoding="utf-8-sig")
    for tier in re.split(r"(?m)^\s*item \[\d+\]:\s*",source)[1:]:
        speaker = re.search(r'(?m)^\s*name\s*=\s*"([^"]+)"',tier)
        if speaker is None:
            continue
        pattern = r'intervals \[\d+\]:\s*xmin\s*=\s*([\d.]+)\s*xmax\s*=\s*([\d.]+)\s*text\s*=\s*"((?:[^"]|"")*)"'
        for start,end,label in re.findall(pattern,tier):
            if re.search(r"[\u3400-\u9fff]",label):
                yield speaker[1],float(start),float(end),label


def dialogue(session,mix,regs,turns,active,speakers,start,step):
    from aishell4_dialogue import download
    from pypinyin import Style, lazy_pinyin
    voice = mix.mean(axis=0)
    count = active.sum(axis=0)
    rows = list(intervals(download("TextGrid",session+".TextGrid")))
    if not rows or not set(speakers)&{p for p,*_ in rows}:
        raise ValueError(f"Missing compatible transcript tiers for {session}")
    hop = round(step*RATE)
    # Prefer the speaker with the most usable labeled solo speech.
    for index in np.argsort(-((count==1)&active).sum(axis=1)):
        person = speakers[index]
        solo = np.repeat(active[index]&(count==1),hop)
        # A guard interval protects neighboring speakers and short overlaps.
        distance = distance_transform_edt(np.r_[False,solo,False])[1:-1]
        allowed = distance>round(.04*RATE)
        events = []
        for name,a,b,label in rows:
            left,right = round((a-start)*RATE),round((b-start)*RATE)
            if name!=person or left<0 or right>len(voice) or right-left<RATE//5:
                continue
            text = "".join(re.findall(r"[\u3400-\u9fff]",label))
            phones = lazy_pinyin(text,style=Style.TONE3,neutral_tone_with_five=True)
            if not all(re.fullmatch(r"[a-z]+[1-5]",p) for p in phones):
                continue
            events.extend(sentence_events(voice[left:right],phones,left))
        same,rival,selected = render_mask(voice,sorted(events),allowed,
                                           target_gain=TARGET_GAIN,ratio=MASK_RATIO,duty=DUTY)
        if selected:
            break
    else:
        raise RuntimeError(f"No eligible Mandarin events in {session}")
    # Label-guided ducking only in exclusive turns; all comparison signals match
    # the source exactly at other sample positions before shared export gain.
    envelope = np.clip(distance/(.035*RATE),0,1)
    attenuation = voice*(1-(1-TARGET_GAIN)*envelope)
    np.testing.assert_array_equal(voice[~solo],attenuation[~solo])
    write_outputs(ROOT/"dialogue"/session,voice,attenuation,same,rival,selected,allowed,
                  source=session,start_s=start,target_speaker=person,
                  speakers_with_solo_turns=int(np.count_nonzero(np.any(active&(count==1),axis=1))),
                  overlap_fraction=float(np.mean(count>1)),pause_fraction=float(np.mean(count==0)),
                  changes_outside_target_solo=0)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material", choices=("single","dialogue"))
    if parser.parse_args().material=="single":
        single()
    else:
        from aishell4_dialogue import ROOT as CACHE, SESSIONS, run
        CACHE.mkdir(parents=True,exist_ok=True)
        for session in SESSIONS:
            run(session,render=dialogue)
