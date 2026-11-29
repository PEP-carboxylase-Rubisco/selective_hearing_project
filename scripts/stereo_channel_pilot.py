"""Two-mic fixed-seat Mandarin pilot. Run from repository root (numpy, scipy, ffmpeg).
Chen Wang and Yue Tan, audio-cmn, CC BY-SA; renders under same terms.
"""
from pathlib import Path
import subprocess
import csv
import numpy as np
from scipy.signal import fftconvolve, stft, istft
from scipy.io.wavfile import write

FS = 16000
OUT = Path("results/stereo_channel_pilot")
OUT.mkdir(exist_ok=True, parents=True)


def clip(path):
    raw = subprocess.check_output(["ffmpeg","-v","error","-i",str(path),"-ar",str(FS),"-ac","1","-f","f32le","-"])
    x = np.frombuffer(raw, "<f4").astype(float)
    active = np.flatnonzero(abs(x) > .025 * max(abs(x)))
    x = x[active[0]:active[-1]+1]
    return .06*x/np.sqrt(np.mean(x*x))


def emit(x, seat, gain, lag):
    # Direct near mic and delayed cross-talk plus a short reflection at far mic.
    impulse = np.zeros(128)
    impulse[lag] = gain
    impulse[lag+72] = .12
    far = fftconvolve(x, impulse)[:len(x)]
    return np.stack((x,far) if seat == 0 else (far,x))


def spectrum(x):
    return stft(x,nperseg=512,noverlap=384)[2]


def steering(registration):
    z = spectrum(registration)
    near = np.argmax(np.sum(abs(z)**2,axis=(1,2)))
    power = np.sum(abs(z[near])**2,axis=-1)
    cross = np.sum(z*z[near].conj(),axis=-1)
    h = cross/(power + max(power)*1e-7)
    h[near] = 1
    return h.T,near


def separate(mix, registrations):
    pairs = [steering(r) for r in registrations]
    h = np.stack([p[0] for p in pairs],axis=-1)
    adj = h.conj().transpose(0,2,1)
    weights = np.linalg.solve(adj@h + .005*np.eye(2),adj)
    estimates = np.einsum("fij,jft->ift",weights,spectrum(mix))
    return [istft(z,nperseg=512,noverlap=384)[1][:mix.shape[1]] for z in estimates], [p[1] for p in pairs]


def sisdr(y,x):
    y,x = y-y.mean(),x-x.mean()
    proj = x*np.dot(x,y)/np.dot(x,x)
    return 10*np.log10(np.sum(proj**2)/(np.sum((y-proj)**2)+1e-16))


def main():
    a = [clip(p) for p in sorted(Path("data/tone_pilot").glob("cmn-ma*.mp3"))]
    b = [clip(p) for p in sorted(Path("data/channel_pilot").glob("b*.mp3"))]
    rows = []
    for i in range(12):
        seats = [i%2,1-i%2]
        gain = [.45,.60,.72][i%3]
        registration = [emit(x,seat,gain,3+j) for j,(x,seat) in enumerate(zip([a[0],b[0]],seats))]
        x = a[1+i%3]
        y = np.pad(b[1+i%4],(160*(i%4),0))
        length = max(len(x),len(y))
        refs = [np.pad(s,(0,length-len(s))) for s in [x,y]]
        mix = sum(emit(s,seat,gain+.02,3+j) for j,(s,seat) in enumerate(zip(refs,seats)))
        mix += np.random.default_rng(i).normal(0,.0008,mix.shape)
        channels, near = separate(mix,registration)
        for j,estimate in enumerate(channels):
            baseline = sisdr(mix[near[j]],refs[j])
            score = sisdr(estimate,refs[j])
            rows.append((i,"AB"[j],baseline,score,score-baseline,int(score>sisdr(estimate,refs[1-j]))))
        if i==8:
            scale=.9/max(np.max(abs(s)) for s in [mix,*channels,*refs])
            for name,s in zip(["stereo_mix","channel_A","channel_B","reference_A","reference_B"],[mix,*channels,*refs]):
                write(OUT/(name+".wav"),FS,np.rint(scale*s.T*32767).astype("<i2"))
    with (OUT/"scores.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["scene","channel","baseline_si_sdr_db","output_si_sdr_db","gain_db","identity_match"])
        writer.writerows(rows)
    gains=[r[-2] for r in rows]
    print("rows, identity matches, min and median improvement:",len(rows),sum(r[-1] for r in rows),min(gains),np.median(gains))
    if min(gains)<=0 or np.median(gains)<3 or not all(r[-1] for r in rows):
        raise RuntimeError("Fixed-seat pilot threshold failed")


if __name__=="__main__":
    main()
