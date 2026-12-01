"""Three people, two microphones, enrollment and test items disjoint."""
import csv
import sys
from pathlib import Path
import numpy as np
from scipy.io.wavfile import write
from stereo_channel_pilot import FS, clip, sisdr
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from hearing.masking import selective_mix
from hearing.spatial import split

OUT = Path("results/three_speakers")


def room(x, seat):
    left_gain,right_gain,delay = [(1,.32,4),(.8,.8,0),(.32,1,-4)][seat]
    def delayed(n):
        return np.pad(x,(n,0))[:len(x)]
    return np.stack([left_gain*delayed(max(0,-delay)),right_gain*delayed(max(0,delay))])


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    banks = [sorted(Path(d).glob(pattern)) for d,pattern in [
        ("data/tone_pilot","*.mp3"),("data/channel_pilot","*.mp3"),("data/third_voice","*.wav")]]
    rows = []
    for scene in range(6):
        regs, refs, stereo = {}, {}, []
        for i,bank in enumerate(banks):
            key = "ABC"[i]
            seat = (scene+i)%3
            regs[key] = room(clip(bank[0]),seat)
            speech = clip(bank[1+scene%(len(bank)-1)])
            s = np.zeros(32000)
            start = i*240
            s[start:start+len(speech)] = speech
            image = room(s,seat)
            stereo.append(image)
            refs[key] = image.mean(axis=0)
        mix = sum(stereo)
        original = mix.mean(axis=0)
        channels = split(mix,regs)
        attenuated,masked = selective_mix(channels,'B')
        assert np.allclose(sum(channels.values()),original,atol=1e-8)
        samples = {"original":original,"attenuated":attenuated,"masked":masked,**channels}
        for k,ref in refs.items():
            similarities = {j:sisdr(channels[k],r) for j,r in refs.items()}
            rows.append([scene,k,max(similarities,key=similarities.get)==k,
                         similarities[k]-sisdr(original,ref),sisdr(attenuated,ref)-sisdr(original,ref),
                         sisdr(masked,ref)-sisdr(original,ref)])
        if scene==0:
            gain=.94/max(np.max(abs(y)) for y in samples.values())
            for key,y in samples.items():
                write(OUT/(key+'.wav'),FS,np.rint(gain*y*32767).astype('<i2'))
    with (OUT/'scores.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['scene','person','identity_match','channel_si_sdri_db','attenuated_final_si_sdri_db','masked_final_si_sdri_db'])
        w.writerows(rows)
    for key in 'ABC':
        sub=[r for r in rows if r[1]==key]
        print(key,sum(r[2] for r in sub),np.median([r[3:] for r in sub],axis=0))


if __name__=='__main__':
    main()
