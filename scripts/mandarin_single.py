"""Render isolated speech controls at a shared output gain."""
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from three_speaker_pilot import clip, FS
from hearing.low_noise import protected_masker


def main():
    root = Path("results/mandarin_single")
    root.mkdir(parents=True,exist_ok=True)
    for recording in sorted(Path("data/mandarin_sentences/A12").glob("*.mp3"))[1:]:
        x = clip(recording)
        masker = protected_masker(x)
        variants = {"original":x,"attenuation":.25*x,"mask_only":masker,
                    "masked":.25*x+masker}
        gain = .94/max(np.max(abs(y)) for y in variants.values())
        ratio = float(np.linalg.norm(masker)/np.linalg.norm(x))
        assert 0<ratio<=.060001
        for name,y in variants.items():
            path = root/f"{recording.stem}_{name}.wav"
            wavfile.write(path,FS,np.rint(y*gain*32767).astype("<i2"))
            rate, pcm = wavfile.read(path)
            assert rate==FS and pcm.shape==x.shape and np.max(abs(pcm))<31000
        report = dict(source=str(recording),gain=gain,sample_rate=FS,
                      target_gain=.25,mask_budget=.06,masker_rms_relative_to_original=ratio,
                      target_to_masker_db=float(20*np.log10(.25/ratio)))
        (root/f"{recording.stem}_report.json").write_text(json.dumps(report,indent=2))
        print(json.dumps(report))


if __name__=="__main__":
    main()
