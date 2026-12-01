"""Equal-energy onset and nasal-tail edits on the estimated B channel."""
import csv
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.linalg import solve_toeplitz
from three_speaker_pilot import DATA, FS, make_scene, model, sisdr, split

OUT = Path("results/mandarin_cues")
STOPS = set("bpdtgk")
NASALS = {"an", "ang", "en", "eng"}


def formants(x):
    """Two candidate LPC resonances near the vowel midpoint; Hz."""
    start = (len(x)-400)//2
    if start < 0:
        return None, None
    frame = x[start:start+400]
    frame = np.r_[frame[0], frame[1:]-.97*frame[:-1]]*np.hamming(400)
    ac = np.correlate(frame,frame,"full")[399:416]
    if ac[0] < 1e-10:
        return None, None
    ac[0] *= 1.0001
    poles = np.roots(np.r_[1,-solve_toeplitz(ac[:-1],ac[1:])])
    hz = np.angle(poles)*FS/(2*np.pi)
    bw = -np.log(np.maximum(abs(poles),1e-10))*FS/np.pi
    valid = sorted(hz[(hz>180)&(hz<4000)&(bw>0)&(bw<450)])
    return tuple(valid[:2]) if len(valid)>=2 else (None,None)


def warp(part, old, new):
    t = np.arange(len(part))
    source = np.interp(t,[0,new,t[-1]],[0,old,t[-1]])
    changed = np.interp(source,t,part)
    w = np.minimum(1,np.minimum(t,t[::-1])/48)
    mid = w*changed
    fixed = (1-w)*part
    aa, bb = mid@mid, fixed@mid
    if aa < 1e-15:
        return part.copy()
    gain = (-bb+np.sqrt(max(0,bb**2+aa*(part@part-fixed@fixed))))/aa
    return fixed+gain*mid


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    banks = [sorted((DATA/s).glob("*.mp3")) for s in ("A11","A12","A13")]
    rows, events = [], []
    for scene in range(6):
        items,labels,refs,regs,mix = make_scene(banks,scene)
        ch = split(mix,regs)
        b = ch["B"]
        original = mix.mean(axis=0)
        base = 1.25*(ch["A"]+ch["C"])+.25*b
        tokens = labels[1][1].split()
        chars = "".join(labels[1][0].split())
        assert len(chars)==len(tokens)
        _,timing = model(b,tokens,0,0,0,phone_tokens=labels[1][2].split())
        delay = 128
        control = np.pad(b,(delay,0))[:len(b)]
        control *= np.linalg.norm(b)/np.linalg.norm(control)
        outputs = {"original":original,"attenuation":base,"delay_control":base+.25*control}
        keyword = next(i for i,_,onset,final,_,a,v,z in timing
                       if onset in STOPS and final in NASALS and (z-v)*FS>=320
                       and (z-a)*FS>=480 and (v-a)*FS>=81)
        for cue in ("stop","nasal"):
            all_edits,local = control.copy(),control.copy()
            for i,p,onset,final,tone,start,voicing,end in timing:
                a,v,z = (min(len(b),round(t*FS)+delay) for t in (start,voicing,end))
                if z-a < 480:
                    continue
                if cue=="stop" and onset in STOPS and 80 <= v-a < z-a-80:
                    old = v-a
                    new = int(np.clip(old*(.55 if onset in "ptk" else 1.55),48,z-a-80))
                elif cue=="nasal" and final in NASALS and z-v>=320:
                    old = z-a-(z-v)//4
                    new = z-a-round((z-a-old)*(1.5 if final.endswith("ng") else .65))
                else:
                    continue
                changed = warp(control[a:z],old,new)
                all_edits[a:z] = changed
                if i==keyword:
                    local[a:z] = changed
                events.append([scene,items[1].stem,cue,i==keyword,i,chars[i],p,start,end,
                               round(old*1000/FS,1),round(new*1000/FS,1),*formants(control[v:z])])
            for scope,m in [("keyword",local),("sentence",all_edits)]:
                err = 20*np.log10(np.linalg.norm(b)/np.linalg.norm(m))
                assert abs(err)<.01 and np.any(m!=control)
                outputs[cue+"_"+scope] = base+.25*m
        for name,y in outputs.items():
            for k,r in refs.items():
                rows.append([scene,name,k,sisdr(y,r)-sisdr(original,r)])
        if scene in (0,1):
            gain = .94/max(abs(y).max() for y in outputs.values())
            for name,y in outputs.items():
                wavfile.write(OUT/(name+".wav" if scene==0 else f"{name}_scene{scene}.wav"),FS,np.rint(y*gain*32767).astype("<i2"))
    for name,header,data in [
        ("scores","scene condition person si_sdri_db",rows),
        ("events","scene source cue local index character pinyin start_s end_s anchor_ms edited_anchor_ms lpc_f1_candidate lpc_f2_candidate",events)]:
        with (OUT/(name+".csv")).open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f)
            w.writerow(header.split())
            w.writerows(data)
    by_scene = {(scene,condition,person):score for scene,condition,person,score in rows}
    with (OUT/"paired_deltas.csv").open("w",newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scene","condition","person","delta_vs_delay_db"])
        for scene,condition,person,score in rows:
            if condition.startswith(("stop_","nasal_")):
                writer.writerow([scene,condition,person,
                                 score-by_scene[scene,"delay_control",person]])
    assert len(rows)==126
    print(f"{len(rows)} scores, {len(events)} edit events")


if __name__=="__main__":
    main()
