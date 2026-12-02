"""Build a self-contained offline demo of additive Mandarin speech masking."""
import base64
import io
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d
from scipy.signal import welch

from soft_sentence_mask import RATE, rms, stationary_noise

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/soft_sentence_mask"
OUT = ROOT / "results/desktop_mask_demo"
TEMPLATE = ROOT / "experiments/friday_demo/demo.html"
SOURCES = ("A12_4", "A13_8")
LEVEL_DB = -10
SMR_DB = -12


def match(signal, level):
    return signal * (level / rms(signal))


def equalize(masker, target):
    """Match broad speech bands using limited gains and the global spectrum."""
    hz, target_power = welch(target, fs=RATE, nperseg=512)
    _, masker_power = welch(masker, fs=RATE, nperseg=512)
    correction = gaussian_filter1d(
        .5 * np.log((target_power+1e-12)/(masker_power+1e-12)), 3
    )
    gain = np.exp(np.clip(correction,-1.15,1.15))
    bins = np.fft.rfftfreq(len(masker),1/RATE)
    return np.fft.irfft(np.fft.rfft(masker)*np.interp(bins,hz,gain),n=len(masker))


def encode(signal):
    assert np.isfinite(signal).all() and np.max(abs(signal)) < 1
    pcm = np.rint(signal*32767).astype("<i2")
    stream = io.BytesIO()
    wavfile.write(stream,RATE,pcm)
    blob = stream.getvalue()
    rate,decoded = wavfile.read(io.BytesIO(blob))
    assert rate==RATE and np.array_equal(pcm,decoded)
    return base64.b64encode(blob).decode("ascii")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    payload, comparisons = {}, []
    fallback = []
    for index,key in enumerate(SOURCES):
        def read(filename):
            rate,data = wavfile.read(SOURCE/key/(filename+".wav"))
            assert rate==RATE
            return data.astype(float)/32767

        target = read("speech_reference_30")
        target = target * (.70/np.max(abs(target)))
        masker = equalize(read("soft_phonetic_30"),target)
        shaped = stationary_noise(np.random.default_rng(914+index).normal(size=len(target)),target)
        output_level = rms(target)*10**(LEVEL_DB/20)
        shelf = 10**(-SMR_DB/20)
        mixture = target + match(masker,rms(target)*shelf)
        gain = output_level/rms(mixture)
        dry = gain*target
        added = gain*match(masker,rms(target)*shelf)
        quiet = match(target,output_level)
        mixed = dry + added
        noise_mix = match(target + match(shaped,rms(target)*shelf),output_level)
        frames = {"original":target,"quiet":quiet,"masked":mixed,
                  "noise":noise_mix,"dry":dry}
        for name in ("quiet","masked","noise"):
            assert abs(20*np.log10(rms(frames[name])/rms(target))-LEVEL_DB)<1e-9
        assert abs(20*np.log10(rms(dry)/rms(added))-SMR_DB)<1e-9
        assert np.allclose(mixed-dry,added)
        payload[key] = {name:encode(x) for name,x in frames.items()}
        comparisons.append({"source":key,"seconds":len(target)/RATE,
                            "mixed_rms_db_relative_to_original":LEVEL_DB,
                            "speech_to_masker_db":SMR_DB,
                            "original_component_db_relative_to_original":20*np.log10(gain)})
        if index==0:
            for name in ("original","quiet","masked"):
                fallback.extend([frames[name],np.zeros(RATE)])

    template = TEMPLATE.read_text(encoding="utf-8")
    assert template.count("__AUDIO_PAYLOAD__")==1
    (OUT/"mandarin_mask_demo.html").write_text(
        template.replace("__AUDIO_PAYLOAD__",json.dumps(payload)),encoding="utf-8")
    wavfile.write(OUT/"mandarin_demo_fallback.wav",RATE,
                  np.rint(np.concatenate(fallback[:-1])*32767).astype("<i2"))
    report = json.dumps(comparisons,indent=2)+"\n"
    (OUT/"report.json").write_text(report,encoding="utf-8")
    print(report)


if __name__=="__main__":
    main()
