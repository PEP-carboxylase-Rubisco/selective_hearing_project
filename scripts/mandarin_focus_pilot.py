"""Reproduce the loudness/foreground tradeoff on six Mandarin scenes."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from mandarin_cue_pilot import OUT as CUES
from three_speaker_pilot import DATA, FS, make_scene, sisdr, split
from hearing.focus import focus

OUT = Path("results/mandarin_focus")


def median(values):
    return round(float(np.median(values)),3)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    banks = [sorted((DATA/s).glob("*.mp3")) for s in ("A11","A12","A13")]
    previous = {}
    with (CUES/"scores.csv").open() as f:
        for row in csv.DictReader(f):
            previous[int(row["scene"]),row["condition"],row["person"]] = float(row["si_sdri_db"])
    rows, budgets = [], []
    for scene in range(6):
        _,_,refs,regs,mix = make_scene(banks,scene)
        tracks = split(mix,regs)
        original = mix.mean(axis=0)
        keep = [tracks["A"],tracks["C"]]
        b = tracks["B"]
        clear,_ = focus(keep,b)
        quiet,added = focus(keep,b,masking=True)
        assert np.allclose(quiet-clear,added)
        relative = np.linalg.norm(added)/np.linalg.norm(b)
        assert relative<=.02500001
        budgets.append(relative)
        variants = {"focus":clear,"quiet_mask":quiet}
        for person,ref in refs.items():
            for old in ("attenuation","stop_keyword"):
                rows.append((scene,old,person,previous[scene,old,person]))
            for name,signal in variants.items():
                rows.append((scene,name,person,sisdr(signal,ref)-sisdr(original,ref)))
        if scene in (0,1):
            # Recover old pre-headroom waveform level by using its known original peak.
            suffix = "_scene1" if scene else ""
            _,old_original = wavfile.read(CUES/("original"+suffix+".wav"))
            _,old_masked = wavfile.read(CUES/("stop_keyword"+suffix+".wav"))
            old = old_masked.astype(float)*abs(original).max()/abs(old_original.astype(float)).max()
            variants.update(original=original,old_mask=old)
            gain = .94/max(abs(signal).max() for signal in variants.values())
            for name,signal in variants.items():
                wavfile.write(OUT/f"{scene}_{name}.wav",FS,np.rint(signal*gain*32767).astype("<i2"))
    with (OUT/"scores.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scene","condition","person","si_sdri_db"])
        writer.writerows(rows)
    summary = {name:{p:median([v for _,c,k,v in rows if c==name and k==p])
                     for p in "ABC"} for name in ("attenuation","stop_keyword","focus","quiet_mask")}
    summary["max_added_rms_relative_to_B"] = max(budgets)
    assert len(rows)==72
    print(json.dumps(summary))
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
