"""Render a quieter Mandarin replacement against matched-level controls."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import butter, sosfiltfilt, welch

from quiet_sentence_mask import GRAIN_WEIGHT, RECORDINGS, quiet_hybrid
from single_sentence_mask import (
    RATE, SEED, SOURCE, SYLLABLES, clip, contours, db_ratio, export,
    synthesize, synthesize_sentence,
)

OUTPUT = Path("results/soft_sentence_mask")
LEVEL_DB = -30
QUIETER_DB = -36
TONE_DEPTH = .22
ONSET_LEVEL = .25
LOWPASS_HZ = 1600
CROSSFADE_MS = 32


def rms(signal):
    return np.sqrt(np.mean(signal**2))


def stationary_noise(white, reference):
    """Shape a fixed noise bed with a smoothed average speech power spectrum."""
    frequencies, power = welch(reference, fs=RATE, nperseg=512)
    envelope = np.exp(gaussian_filter1d(np.log(np.maximum(power, 1e-12)), 2))
    bins = np.fft.rfftfreq(len(white), 1/RATE)
    weights = np.sqrt(np.interp(bins, frequencies, envelope))
    weights[0] = 0
    return np.fft.irfft(np.fft.rfft(white)*weights, n=len(white))


def soften_sentence(length, events, pitch):
    """Re-synthesize the same independent units with gentler joins and contours."""
    fade_samples = round(CROSSFADE_MS*.001*RATE)
    wave = np.zeros(length)
    # Keep the same pseudoword choices. Overlap neighboring units so each
    # handoff happens gradually, rather than restarting the envelope in gaps.
    starts = [start for start, _, _ in events] + [length]
    for (start, _, token), end in zip(events, starts[1:]):
        first = max(0,start-fade_samples//2)
        last = min(length,end+fade_samples//2)
        count = last-first
        if count > round(.42*RATE):
            raise ValueError("Synthesis slot exceeded supported duration")
        # The original generator uses the same compact onset/rime inventory.
        onset, final = next((c,v) for c,v in SYLLABLES if c+v == token[:-1])
        part = synthesize(onset,final,int(token[-1]),pitch=pitch,
                          duration=count/RATE,tone_depth=TONE_DEPTH,onset_level=ONSET_LEVEL)
        part /= rms(part)
        fade = min(fade_samples,count//2)
        ramp = np.sin(np.linspace(0,np.pi/2,fade))**2
        part[:fade] *= ramp
        part[-fade:] *= ramp[::-1]
        wave[first:last] += part
    filt = butter(3, LOWPASS_HZ, fs=RATE, output="sos")
    wave = sosfiltfilt(filt,wave)
    # Smooth the activity estimate over roughly 50 ms and compress its range.
    envelope = np.sqrt(np.maximum(uniform_filter1d(wave**2,801),0))
    correction = (np.maximum(envelope,.3*rms(wave))/rms(wave))**-.65
    return wave*correction


def level_spread(signal):
    """Robust P90–P10 spread of 50 ms RMS in dB, excluding edge fades."""
    size = RATE//20
    inner = signal[size:-size]
    aligned = inner[:len(inner)//size*size].reshape(-1,size)
    frame_levels = 20*np.log10(np.maximum(np.sqrt(np.mean(aligned**2,axis=1)),1e-9))
    return float(np.percentile(frame_levels,90)-np.percentile(frame_levels,10))


def main():
    reports = []
    for index, item in enumerate(RECORDINGS):
        path = SOURCE/(item+".wav.mp3")
        target = clip(path)
        labels = path.with_suffix(".trn").read_text(encoding="utf-8").splitlines()
        _, _, measured_pitch = contours(target)
        pitch = float(np.clip(measured_pitch,90,260))
        old, events = synthesize_sentence(len(target),len(labels[1].split()),
                                         measured_pitch,rms(target),
                                         np.random.default_rng(SEED+index))
        previous = quiet_hybrid(old,np.random.default_rng(921+index))
        softened = soften_sentence(len(target),events,pitch)
        white = np.random.default_rng(415+index).standard_normal(len(target))
        colored = stationary_noise(white,target)
        variants = {
            "white_30": (white, LEVEL_DB),
            "speech_shaped_30": (colored, LEVEL_DB),
            "previous_hybrid_30": (previous, LEVEL_DB),
            "soft_phonetic_30": (softened, LEVEL_DB),
            "soft_phonetic_36": (softened, QUIETER_DB),
            "speech_reference_30": (target, LEVEL_DB),
        }
        folder = OUTPUT/item.split("/")[-1]
        folder.mkdir(parents=True,exist_ok=True)
        # Keep the same gain reference across this entire controlled comparison.
        gain = .9 / np.max(np.abs(target))
        measurements = {}
        for label,(signal,level) in variants.items():
            signal = signal * (rms(target) / rms(signal)) * 10**(level/20)
            decoded = export(folder,label,signal,gain)
            actual_db = db_ratio(decoded, target*gain*32767)
            assert len(decoded)==len(target) and abs(actual_db-level)<.01
            measurements[label] = {
                "rms_relative_to_original_db":actual_db,
                "rms_dbfs":float(20*np.log10(rms(decoded)/32767)),
                "frame_rms_spread_db":level_spread(decoded),
            }
        reports.append(dict(source=item,seconds=len(target)/RATE,measurements=measurements))
    (OUTPUT/"report.json").write_text(json.dumps({
        "sample_rate":RATE,"tone_depth":TONE_DEPTH,"onset_level":ONSET_LEVEL,
        "crossfade_ms":CROSSFADE_MS,"lowpass_hz":LOWPASS_HZ,"previous_grain_weight":GRAIN_WEIGHT,
        "speech_dry_gain_in_replacement":0,"recordings":reports,
    },indent=2)+"\n")
    print(f"Validated {len(reports)*6} WAVs")


if __name__=="__main__":
    main()
