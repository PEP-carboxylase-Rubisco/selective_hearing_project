"""Rank balanced three-speaker windows in a local SmoothConv download."""
import argparse, csv, json
from pathlib import Path
import numpy as np
from scipy.io import wavfile

def union_duration(intervals):
    total=0.0
    for a,b in sorted(intervals):
        if not total: start,end=a,b; total=end-start
        elif a<=end: total=max(total,end-b+a) if False else total; end=max(end,b)
        else: total+=b-a; start,end=a,b
    return total

def overlap_duration(groups):
    events=[]
    for spans in groups.values():
        merged=[]
        for a,b in sorted(spans):
            if merged and a<=merged[-1][1]: merged[-1]=(merged[-1][0],max(merged[-1][1],b))
            else: merged.append((a,b))
        for a,b in merged: events.extend(((a,1),(b,-1)))
    events.sort(); active=0; prev=events[0][0] if events else 0; total=0.; i=0
    while i<len(events):
        t=events[i][0]
        if active>=2: total+=t-prev
        delta=0
        while i<len(events) and events[i][0]==t: delta+=events[i][1]; i+=1
        active+=delta; prev=t
    return total

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True); p.add_argument("--output",type=Path,default=Path("results/smoothconv_candidates.csv"))
    p.add_argument("--window",type=float,default=20); p.add_argument("--step",type=float,default=5)
    p.add_argument("--min-speaker-seconds",type=float,default=2.5); p.add_argument("--max-duration-ratio",type=float,default=1.6)
    p.add_argument("--max-level-spread-db",type=float,default=5); p.add_argument("--max-overlap-ratio",type=float,default=.18)
    p.add_argument("--min-switches",type=int,default=3); args=p.parse_args()
    found=[]
    for annotation in sorted(args.root.rglob("*.json")):
        audio_path=annotation.with_suffix(".wav")
        if not audio_path.exists(): continue
        payload=json.loads(annotation.read_text(encoding="utf-8"))
        rows=[]
        for item in payload.get("instances",[]):
            speaker=(item.get("attributes") or {}).get("speaker")
            try: a,b=float(item["start"]),float(item["end"])
            except (KeyError,TypeError,ValueError): continue
            try: ch=int(item.get("channelIndex"))
            except (TypeError,ValueError): ch=None
            if speaker and speaker!="unknown" and b>a: rows.append((a,b,str(speaker),ch))
        if not rows: continue
        sr,audio=wavfile.read(str(audio_path),mmap=True); channels=1 if audio.ndim==1 else audio.shape[1]
        duration=len(audio)/sr; mapping={}
        for a,b,s,ch in rows:
            if ch is None or ch<0 or ch>=channels: mapping=None; break
            mapping.setdefault(s,set()).add(ch)
        if mapping is not None:
            if any(len(v)!=1 for v in mapping.values()): mapping=None
            else:
                mapping={k:next(iter(v)) for k,v in mapping.items()}
                if len(set(mapping.values()))!=len(mapping): mapping=None
        for start in np.arange(0,duration-args.window+1e-6,args.step):
            end=start+args.window; groups={}
            for a,b,s,ch in rows:
                lo,hi=max(a,start),min(b,end)
                if hi>lo: groups.setdefault(s,[]).append((lo,hi))
            active={s:v for s,v in groups.items() if union_duration(v)>=args.min_speaker_seconds}
            if len(active)!=3: continue
            speakers=sorted(active); durations={s:union_duration(active[s]) for s in speakers}
            ratio=max(durations.values())/min(durations.values())
            if ratio>args.max_duration_ratio: continue
            turns=sorted([r for r in rows if r[2] in active and r[1]>start and r[0]<end])
            switches=sum(turns[i][2]!=turns[i-1][2] for i in range(1,len(turns)))
            overlap=overlap_duration(active)/args.window
            if switches<args.min_switches or overlap>args.max_overlap_ratio: continue
            levels={}; spread=None
            if mapping is not None and audio.ndim==2:
                for s in speakers:
                    vals=[]
                    for a,b,who,ch in turns:
                        if who!=s: continue
                        seg=audio[int(max(start,a)*sr):int(min(end,b)*sr),mapping[s]].astype(float)
                        if np.issubdtype(audio.dtype,np.integer): seg/=max(float(np.iinfo(audio.dtype).max),1.)
                        if len(seg): vals.append(20*np.log10(max(np.sqrt(np.mean(seg**2)),1e-9)))
                    if not vals: levels={}; break
                    levels[s]=float(np.median(vals))
                if levels:
                    spread=max(levels.values())-min(levels.values())
                    if spread>args.max_level_spread_db: continue
            score=2*(ratio-1)+(.12*spread if spread is not None else .8)+4*abs(overlap-.06)-.025*min(switches,12)
            found.append({"audio":str(audio_path),"start_s":round(float(start),3),"end_s":round(float(end),3),
              "speakers":";".join(speakers),"speech_seconds":json.dumps(durations,ensure_ascii=False),
              "duration_ratio":round(float(ratio),3),"overlap_ratio":round(float(overlap),4),
              "turn_count":len(turns),"speaker_switches":switches,
              "level_spread_db":"" if spread is None else round(float(spread),2),
              "speaker_levels_dbfs":json.dumps(levels,ensure_ascii=False),
              "accent_review":"manual_listening_required","score_lower_is_better":round(float(score),4)})
    found.sort(key=lambda x:x["score_lower_is_better"]); args.output.parent.mkdir(parents=True,exist_ok=True)
    fields=list(found[0]) if found else ["audio","start_s","end_s","speakers","speech_seconds","duration_ratio","overlap_ratio","turn_count","speaker_switches","level_spread_db","speaker_levels_dbfs","accent_review","score_lower_is_better"]
    with args.output.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(found)
    print(f"Found {len(found)} candidate windows -> {args.output}")

if __name__=="__main__": main()
