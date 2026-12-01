"""Render equal-RMS genuine-vs-competitor contrasts and test block scheduling."""
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.io import wavfile
from three_speaker_pilot import clip
from hearing.phonetic_competitor import RATE, Stream, synthesize


def main():
    output = Path("results/phonetic_competitor")
    output.mkdir(parents=True,exist_ok=True)
    timings = []
    facts = []
    demos = [("ma2","m","a",2,"tone",clip(Path("data/tone_pilot/cmn-ma2.mp3"))),
             ("pan4","p","an",4,"phone",synthesize("p","an",4)),
             ("mang2","m","ang",2,"phone",synthesize("m","ang",2))]
    for name,onset,rime,tone,mode,x in demos:
        stream = Stream()
        start = perf_counter_ns()
        assert stream.submit(onset,rime,tone,mode)
        timings.append((perf_counter_ns()-start)/1e6)
        assert not stream.submit(onset,rime,tone,mode)
        chunks = [stream.render(160) for _ in range(30)]
        assert not np.any(stream.render(160))
        rival = np.concatenate(chunks)
        expected = Stream()
        assert expected.submit(onset,rime,tone,mode)
        np.testing.assert_array_equal(rival,expected.render(4800))
        anchor = int(np.flatnonzero(abs(x)>.1*max(abs(x)))[0])
        # Alignment is prescribed for this offline control, not recognized live.
        target = np.pad(x,(0,max(0,anchor+len(rival)-len(x))))
        match = np.pad(synthesize(onset,rime,tone),(anchor,len(target)-anchor-4800))
        rival = np.pad(rival,(anchor,len(target)-anchor-4800))
        for m in (match,rival):
            m *= np.linalg.norm(target)*.5/np.linalg.norm(m)
            assert abs(20*np.log10(np.linalg.norm(target)/np.linalg.norm(m))-6.0206)<.001
        variants = dict(original=target,matched=target+match,competitor=target+rival,
                        competitor_only=rival)
        gain = .94/max(abs(y).max() for y in variants.values())
        for key,y in variants.items():
            pcm = np.rint(y*gain*32767).astype("<i2")
            wavfile.write(output/f"{name}_{key}.wav",RATE,pcm)
            fs,decoded = wavfile.read(output/f"{name}_{key}.wav")
            assert fs==RATE and np.array_equal(decoded,pcm)
        facts.append(dict(item=name,mode=mode,real_target=name=="ma2",target_to_masker_db=6.0206))
    report = dict(comparisons=facts,block_ms=10,synthesis_ms=timings,
                  timing_scope="Synthesis only; upstream recognition and audio I/O excluded")
    (output/"report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report))


if __name__=="__main__":
    main()
