"""Whole-sentence Mandarin replacement and reproducible solo listening comparisons."""
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hearing.masking import contours
from hearing.phonetic_competitor import RATE, synthesize
from hearing.utterance_mask import scramble_turn
from stereo_channel_pilot import clip

SOURCE = Path("data/mandarin_sentences")
OUTPUT = Path("results/single_sentence_mask")
SEED = 804
SCRAMBLE_SEED = 763
CONDITIONS = ("original", "scrambled", "phonetic")
SYLLABLES = (
    ("m", "a"), ("m", "an"), ("m", "ang"), ("m", "eng"),
    ("b", "a"), ("b", "an"), ("p", "a"), ("p", "ang"),
    ("d", "an"), ("d", "eng"), ("t", "an"), ("t", "ang"),
    ("g", "an"), ("g", "eng"), ("k", "a"), ("k", "ang"),
)


def synthesize_sentence(samples, syllables, pitch, rms, rng):
    """Synthesize fresh phonetic units using only coarse sentence properties."""
    if samples <= 0 or syllables <= 0 or rms <= 0:
        raise ValueError("Expected a nonempty recorded utterance")
    weights = rng.uniform(.78, 1.22, syllables)
    edges = np.rint(np.r_[0.0, np.cumsum(weights)] * samples / weights.sum()).astype(int)
    edges[-1] = samples
    wave = np.zeros(samples)
    events = []
    tone_order = rng.permutation(np.resize(np.arange(1, 5), syllables))
    previous = -1
    for index, (start, end) in enumerate(zip(edges[:-1], edges[1:])):
        candidate_count = len(SYLLABLES) - int(previous >= 0)
        draw = int(rng.integers(candidate_count))
        choice = draw + int(previous >= 0 and draw >= previous)
        previous = choice
        onset, final = SYLLABLES[choice]
        tone = int(tone_order[index])
        # Add mild stress and slower pitch variation across the generated phrase.
        register = float(np.clip(pitch*(1.06-.12*index/syllables), 90, 260))
        slot_samples = int(end - start)
        if not slot_samples:
            continue
        pause = .25 if (index+1) % 7 == 0 else .04
        voiced_samples = min(round(slot_samples * (1-pause)), round(.42*RATE))
        if voiced_samples < round(.10*RATE):
            raise ValueError("Syllable slots are too short for this synthesis bank")
        generated = synthesize(onset, final, tone, pitch=register,
                               duration=voiced_samples/RATE)
        generated *= rng.uniform(.75, 1.20) / np.sqrt(np.mean(generated**2))
        wave[start:start+voiced_samples] = generated
        events.append((int(start), int(start+voiced_samples), onset+final+str(tone)))
    wave *= rms / np.sqrt(np.mean(wave**2))
    return wave, events


def db_ratio(signal, reference):
    return float(20 * np.log10(np.linalg.norm(signal) / np.linalg.norm(reference)))


def export(directory, name, wave, gain):
    path = directory / (name + ".wav")
    samples = np.rint(wave * gain * 32767).astype("<i2")
    wavfile.write(path, RATE, samples)
    rate, decoded = wavfile.read(path)
    assert rate == RATE and np.array_equal(samples, decoded)
    assert 0 < np.max(np.abs(decoded)) <= 29491
    return decoded.astype(float)


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def main():
    references = sorted(p for p in SOURCE.glob("A*/*.mp3") if not p.stem.startswith(
        ("A11_0.", "A12_3.", "A13_6.")))
    if len(references) != 6:
        raise ValueError("Expected six held-out THCHS-30 test recordings")
    reports, trial_sources = [], []
    for index, path in enumerate(references):
        name = path.name.split(".")[0]
        words, pinyin, *_ = path.with_suffix(".trn").read_text(encoding="utf-8").splitlines()
        original = clip(path)
        scrambled = scramble_turn(original, RATE, np.random.default_rng(SCRAMBLE_SEED))
        _, _, pitch = contours(original)
        syllables = len(pinyin.split())
        rng = np.random.default_rng(SEED+index)
        phonetic, events = synthesize_sentence(len(original), syllables, pitch,
                                              np.sqrt(np.mean(original**2)), rng)
        variants = {"original": original, "scrambled": scrambled, "phonetic": phonetic}
        assert len(events)==syllables and np.isfinite(phonetic).all()
        assert not np.array_equal(original, phonetic)
        gain = .90/max(np.max(abs(wave)) for wave in variants.values())
        directory = OUTPUT / "comparison" / name
        directory.mkdir(parents=True, exist_ok=True)
        exported = {label:export(directory,label,wave,gain) for label,wave in variants.items()}
        rms_errors = {label:db_ratio(exported[label],exported["original"])
                      for label in ("scrambled","phonetic")}
        assert max(map(abs,rms_errors.values())) < .001
        write_csv(directory/"generated_units.csv",["start_sample","end_sample","generated_pinyin"],events)
        reports.append(dict(source=name,seconds=len(original)/RATE,generated_units=len(events),
                            phonetic_dry_gain=0,phonetic_processed_fraction=1.0,common_gain=gain,
                            rms_error_db=rms_errors,phonetic_seed=SEED+index,
                            scramble_seed=SCRAMBLE_SEED))
        trial_sources.append((name,"".join(words.split())))

    key = []
    for group in range(3):
        destination = OUTPUT/"blind"/f"group_{group+1}"
        destination.mkdir(parents=True, exist_ok=True)
        order = np.random.default_rng(SEED+group).permutation(len(trial_sources))
        for trial,index in enumerate(order,1):
            name,reference = trial_sources[index]
            condition = CONDITIONS[(group+index)%len(CONDITIONS)]
            shutil.copyfile(OUTPUT/"comparison"/name/(condition+".wav"),destination/f"{trial:02}.wav")
            key.append((group+1,trial,name,condition,reference))
        write_csv(destination/"response.csv",["trial","transcript","idea_understood","comfort_1_to_5"],
                  [(i,"","","") for i in range(1,len(trial_sources)+1)])
        (destination/"instructions.txt").write_text(
            "按编号各听一次，保持播放器音量一致。写下听到的字，没听清的留空。\n"
            "idea_understood 写 1 表示听出了句子大意，写 0 表示没有。\n"
            "comfort_1_to_5 写 1 到 5，1 最不舒服，5 最舒服。只完成一个组。\n",
            encoding="utf-8")
    assert len({(name,condition) for _,_,name,condition,_ in key}) == 18
    write_csv(OUTPUT/"key.csv",["group","trial","source","condition","reference"],key)
    report = dict(sample_rate=RATE, conditions=CONDITIONS, reports=reports)
    (OUTPUT/"report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
