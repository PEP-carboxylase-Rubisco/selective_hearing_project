"""Offline three-reader Mandarin experiment. Run from repository root."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile
from stereo_channel_pilot import clip, FS, sisdr
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from hearing.spatial import split
from hearing.mandarin_phones import model

DATA = Path("data/mandarin_sentences")
OUT = Path("results/three_mandarin")


def room(x, seat):
    left,right,delay = [(1,.32,4),(.8,.8,0),(.32,1,-4)][seat]
    def delayed(n):
        return np.pad(x,(n,0))[:len(x)]
    return np.stack([left*delayed(max(0,-delay)),right*delayed(max(0,delay))])


def make_scene(banks,scene):
    items = [bank[1+scene%2] for bank in banks]
    labels = [p.with_suffix(".trn").read_text(encoding="utf-8").splitlines() for p in items]
    refs,regs,images = {},{},[]
    sources = [np.pad(clip(p),(i*240,0)) for i,p in enumerate(items)]
    for i,bank in enumerate(banks):
        key = "ABC"[i]
        seat = (scene+i)%3
        regs[key] = room(clip(bank[0]),seat)
        src = sources[i]
        image = room(np.pad(src,(0,max(map(len,sources))-len(src))),seat)
        images.append(image)
        refs[key] = image.mean(axis=0)
    mix = sum(images)
    return items,labels,refs,regs,mix


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    banks = [sorted((DATA/s).glob("*.mp3")) for s in ("A11","A12","A13")]
    if any(len(bank)!=3 for bank in banks):
        raise ValueError("Expected three attributed THCHS-30 recordings per speaker")
    scores = []
    alignments = []
    for scene in range(6):
        items, labels, refs, regs, mix = make_scene(banks,scene)
        original = mix.mean(axis=0)
        channels = split(mix,regs)
        if not np.allclose(sum(channels.values()),original,atol=1e-8):
            raise RuntimeError("Channel reconstruction failed")
        b = channels["B"]
        atten = 1.25*(channels["A"]+channels["C"])+.25*b
        outputs = {"original":original,"attenuation":atten}
        configs = {"reversal_control":(0,0,0),"initial":(.18,0,0),
                   "final":(0,.14,0),"one_syllable":(0,0,0),"joint":(.18,.14,0),"joint_tone":(.18,.14,.25)}
        for key,(a,f,t) in configs.items():
            masker,timing = model(b,labels[1][1].split(),a,f,t,
                                  phone_tokens=labels[1][2].split(),
                                  edits={1:(.18,.14)} if key=="one_syllable" else None)
            ratio = 20*np.log10(np.linalg.norm(b)/np.linalg.norm(masker))
            if not np.isfinite(ratio) or abs(ratio)>.01:
                raise RuntimeError("Masker level check failed")
            outputs[key] = atten+.25*masker
            if key=="joint":
                alignments.extend((scene,*row) for row in timing)
        for key,ref in refs.items():
            matches = {j:sisdr(channels[key],r) for j,r in refs.items()}
            for name,y in outputs.items():
                scores.append([scene,key,items["ABC".index(key)].stem,name,
                               max(matches,key=matches.get)==key,
                               sisdr(y,ref)-sisdr(original,ref)])
        if scene==0:
            gain=.94/max(np.max(abs(y)) for y in outputs.values())
            for name,y in outputs.items():
                wavfile.write(OUT/(name+".wav"),FS,np.rint(gain*y*32767).astype("<i2"))
    import json
    summary = {}
    for condition in outputs:
        summary[condition] = {key:round(float(np.median(
            [row[-1] for row in scores if row[1]==key and row[3]==condition])),3)
            for key in refs}
    checks = [row for row in scores if row[3]=="original"]
    summary["identity_matches"] = sum(int(row[4]) for row in checks)
    summary["channel_count"] = len(checks)
    report = json.dumps(summary,indent=2)
    print(report)
    (OUT/"summary.json").write_text(report)
    for name,header,rows in [
        ("scores",["scene","person","recording","condition","matched","final_si_sdri_db"],scores),
        ("timing",["scene","index","pinyin","initial","final","tone","start","estimated_vowel","end"],alignments)]:
        with (OUT/(name+".csv")).open("w",newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)


if __name__=="__main__":
    main()
