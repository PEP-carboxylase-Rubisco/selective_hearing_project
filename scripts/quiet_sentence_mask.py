"""Compare low-level Mandarin replacements on single-speaker recordings."""
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from single_sentence_mask import (
    RATE, SEED, SOURCE, clip, contours, db_ratio, export, scramble_turn,
    synthesize_sentence,
)

OUT = Path("results/quiet_sentence_mask")
BASE_DB = -18
LOW_DB = -24
GRAIN_WEIGHT = .22
GRAIN_CUTOFF_HZ = 2800
RECORDINGS = ("A11/A11_1", "A11/A11_2", "A12/A12_4", "A12/A12_5", "A13/A13_7", "A13/A13_8")


def match_rms(signal, reference):
    return signal * (np.linalg.norm(reference) / np.linalg.norm(signal))


def quiet_hybrid(phonetic, rng):
    """Decorrelate the generated rhythm using speech grains from the synthetic track."""
    shuffled = scramble_turn(phonetic, RATE, rng)
    lowpass = butter(4, GRAIN_CUTOFF_HZ, fs=RATE, output="sos")
    softer_grains = match_rms(sosfiltfilt(lowpass, shuffled), phonetic)
    blend = (1-GRAIN_WEIGHT)*phonetic + GRAIN_WEIGHT*softer_grains
    return match_rms(blend, phonetic)


def main():
    reports = []
    for index, recording in enumerate(RECORDINGS):
        source = SOURCE / (recording+".wav.mp3")
        original = clip(source)
        labels = source.with_suffix(".trn").read_text(encoding="utf-8").splitlines()
        _, _, pitch = contours(original)
        phonetic, _ = synthesize_sentence(
            len(original), len(labels[1].split()), pitch, float(np.sqrt(np.mean(original**2))),
            np.random.default_rng(SEED+index),
        )
        hybrid = quiet_hybrid(phonetic, np.random.default_rng(921+index))
        assert np.isfinite(hybrid).all() and not np.array_equal(hybrid, phonetic)
        gain = .90/np.max(np.abs(original))
        levels = {
            "original_18db_down": (original, BASE_DB),
            "phonetic_18db_down": (phonetic, BASE_DB),
            "hybrid_18db_down": (hybrid, BASE_DB),
            "hybrid_24db_down": (hybrid, LOW_DB),
        }
        directory = OUT / source.name.split(".")[0]
        directory.mkdir(parents=True, exist_ok=True)
        reference = export(directory, "original_reference", original, gain)
        rms_relative = {}
        for name, (signal, db) in levels.items():
            decoded = export(directory, name, signal*10**(db/20), gain)
            assert len(decoded) == len(reference)
            rms_relative[name] = db_ratio(decoded, reference)
            assert abs(rms_relative[name]-db)<.005
        reports.append({"source":recording, "seconds":len(original)/RATE,
                        "rms_relative_to_reference_db":rms_relative,
                        "dry_speech_gain_in_hybrid":0.0, "pcm_output_gain":gain})

    report = {"sample_rate":RATE, "grain_mix_weight":GRAIN_WEIGHT,
              "grain_lowpass_hz":GRAIN_CUTOFF_HZ, "recordings":reports}
    (OUT/"report.json").write_text(json.dumps(report, indent=2)+"\n",encoding="utf-8")
    print(f"Validated {len(reports)*5} WAV files. RMS levels match targets within 0.005 dB.")


if __name__=="__main__":
    main()
