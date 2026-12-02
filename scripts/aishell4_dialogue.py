"""Evaluate focus on uninterrupted AISHELL-4 conversations with labeled enrollment."""
import csv
import json
import subprocess
import urllib.request
from functools import partial
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from hearing.spatial import split
from hearing.focus import focus
from hearing.low_noise import protected_masker

RATE = 16000
ROOT = Path("results/aishell4_dialogue")
URL = "https://huggingface.co/datasets/AISHELL/AISHELL-4/resolve/c059452fb9fe77b947b69ff4058f19e7eb6bbb0c/test"
SESSIONS = ("L_R004S01C01","L_R004S02C01")


def download(folder, name):
    path = ROOT/name
    if not path.exists():
        temp = path.with_suffix(".partial")
        urllib.request.urlretrieve(f"{URL}/{folder}/{name}",temp)
        temp.replace(path)
    return path


def read_audio(audio, seconds, length, *, all_microphones):
    routing = [] if all_microphones else ["-af","pan=stereo|c0=c0|c1=c4"]
    raw = subprocess.check_output(["ffmpeg","-v","error","-ss",str(seconds),"-i",str(audio),
        "-t",str(length),*routing,"-ar",str(RATE),"-f","f32le","-"])
    return np.frombuffer(raw,"<f4").reshape(-1,8 if all_microphones else 2).T.astype(float)


def run(session, render=None, *, all_microphones=False):
    annotation = download("TextGrid",session+".rttm")
    turns = []
    for line in annotation.read_text().splitlines():
        fields = line.split()
        if fields and fields[0]=="SPEAKER":
            start,duration = map(float,fields[3:5])
            turns.append((start,start+duration,fields[7]))
    speakers = sorted({p for _,_,p in turns})
    assert len(speakers)>=3
    step = .02
    time = np.arange(0,max(b for _,b,_ in turns),step)
    active = np.array([np.any([(time>=a)&(time<b) for a,b,p in turns if p==key],axis=0)
                       for key in speakers])
    count = active.sum(axis=0)
    width = 6000
    duration = width*step
    candidates = []
    for start in range(500,len(time)-width,100):
        w = slice(start,start+width)
        prior = active & (count==1)
        prior[:,w] = False
        exclusive = active[:,w] & (count[w]==1)
        if prior.sum(axis=1).min()<50 or (exclusive.sum(axis=1)>=25).sum()<4:
            continue
        pause = float(np.mean(count[w]==0))
        overlap = float(np.mean(count[w]>1))
        if pause>.001 and overlap<.55:
            candidates.append((int((exclusive.sum(axis=1)>=25).sum()),float(np.percentile(exclusive.sum(axis=1),25)),start,pause,overlap))
    if not candidates:
        raise RuntimeError(f"No eligible continuous window: {session}")
    _,_,start,pause,overlap = max(candidates)
    audio = download("wav",session+".flac")

    read = partial(read_audio, audio, all_microphones=all_microphones)

    mix = read(start*step,duration)
    assert mix.shape==(8 if all_microphones else 2,round(duration*RATE))
    # Use only exclusive labeled turns outside the test window for registration.
    regs = {}
    for i,p in enumerate(speakers):
        eligible = active[i] & (count==1)
        eligible[start:start+width] = False
        edges = np.flatnonzero(np.diff(np.r_[False,eligible,False]))
        spans = sorted(zip(edges[::2],edges[1::2]),key=lambda ab:ab[1]-ab[0],reverse=True)
        clips = [read((a+5)*step,min(3,(b-a-10)*step)) for a,b in spans[:4] if b-a>=30]
        if not clips:
            raise RuntimeError(f"No contiguous registration for {p}")
        regs[p] = np.concatenate(clips,axis=1)
    if render is not None:
        return render(session,mix,regs,turns,active[:,start:start+width],speakers,start*step,step)
    tracks = split(mix,regs)
    original = mix.mean(axis=0)
    assert np.allclose(sum(tracks.values()),original,atol=1e-7)
    selected = min((p for i,p in enumerate(speakers) if np.sum(active[i,start:start+width] & (count[start:start+width]==1))>=25),
                   key=lambda p: np.sum(active[speakers.index(p),start:start+width]))
    kept = [tracks[p] for p in speakers if p!=selected]
    focused,_ = focus(kept,tracks[selected])
    baseline = sum(kept)+.25*tracks[selected]
    # Learn target vs others using disjoint exclusive turns selected for enrollment.
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import stft
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    def features(stereo):
        _, time, z = stft(stereo,fs=RATE,nperseg=512,noverlap=192)
        bands = np.array_split(z[:,2:129],12,axis=1)
        power = np.array([np.sum(abs(b)**2,axis=1) for b in bands])
        cross = np.array([np.sum(b[0]*b[1].conj(),axis=0) for b in bands])
        coherence = cross/np.sqrt(power[:,0]*power[:,1]+1e-15)
        level = np.log(power.sum(axis=1)+1e-10)
        level -= level.mean(axis=0)
        ratio = np.log((power[:,0]+1e-10)/(power[:,1]+1e-10))
        feats = np.vstack([level,ratio,coherence.real,coherence.imag]).T
        return time, feats

    examples = [features(regs[p])[1] for p in speakers]
    y = np.repeat([p==selected for p in speakers],[len(x) for x in examples])
    classifier = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
    classifier.fit(np.concatenate(examples),y)
    timestamps, data = features(mix)
    probability = gaussian_filter1d(classifier.predict_proba(data)[:,1],5)
    gate = np.clip((probability-.65)/.30,0,1)
    # Attenuate the mixture during confident target turns; abstain otherwise.
    envelope = np.interp(np.arange(len(original))/RATE,timestamps,gate)
    gated = original*(1-.85*envelope)
    outputs = {"original":original,"fixed_gain":baseline,"focus":focused,"turn_gate":gated}
    added = protected_masker(tracks[selected],kept)
    foreground = max((p for p in speakers if p!=selected),
                     key=lambda p: active[speakers.index(p),start:start+width].sum())
    outputs["protected_mask"] = focused+added
    outputs["directional_boost"] = focused+.50*tracks[foreground]
    outputs["mask_and_boost"] = outputs["directional_boost"]+added
    assert np.allclose(outputs["protected_mask"]-focused,added)
    assert np.linalg.norm(added)<=.060001*np.linalg.norm(tracks[selected])
    gain = .94/max(np.max(abs(x)) for x in outputs.values())
    for name,x in outputs.items():
        wavfile.write(ROOT/f"{session}_{name}.wav",RATE,np.rint(gain*x*32767).astype("<i2"))
    with (ROOT/f"{session}_turns.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["start_in_clip_sec","end_in_clip_sec","speaker"])
        for a,b,p in turns:
            if b>start*step and a<(start+width)*step:
                writer.writerow([round(max(0,a-start*step),3),round(min(duration,b-start*step),3),p])
    rows = []
    for p in speakers:
        solo = active[speakers.index(p),start:start+width] & (count[start:start+width]==1)
        mask = np.repeat(solo,320)
        if not mask.any():
            continue
        for name,x in outputs.items():
            db = 10*np.log10((np.sum(x[mask]**2)+1e-12)/(np.sum(original[mask]**2)+1e-12))
            rows.append((p,p==selected,name,round(float(db),3)))
    with (ROOT/f"{session}_solo_levels.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["speaker","suppressed","condition","relative_level_db"])
        writer.writerows(rows)
    report = dict(session=session,speakers=len(speakers),start_s=start*step,
                  pause=pause,overlap=overlap,target=selected,foreground=foreground,
                  foreground_gain=1.5,mask_budget=.06,common_gain=gain,
                  masker_rms_relative_to_estimated_target=float(
                      np.linalg.norm(added)/max(np.linalg.norm(tracks[selected]),1e-12)),
                  solo_levels=rows)
    (ROOT/f"{session}_report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report))


if __name__=="__main__":
    ROOT.mkdir(parents=True,exist_ok=True)
    for session in SESSIONS:
        run(session)
