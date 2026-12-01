"""Reproduce equal-energy controls and test causal timing on Mandarin recordings."""
import csv
import random
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hearing.aligned_playback import AlignedPlayback
from hearing.phonetic_competitor import RATE, rival, synthesize
from stereo_channel_pilot import clip
from score_phonetic_latency import score

OUT = Path("results/phonetic_latency")
BLOCK = RATE//100
OFFSETS = (0, 80, 160)


def simulate(target, masker, ready_ms, buffer_ms):
    playback = AlignedPlayback(buffer_ms*RATE//1000)
    ready = ready_ms*RATE//1000
    cue_end = len(target)
    padded = np.pad(target,(0,buffer_ms*RATE//1000+len(masker)+ready+BLOCK))
    pieces, additions = [], []
    for start in range(0,len(padded),BLOCK):
        if start == ready:
            slip = playback.submit(masker,0,cue_end)
        voice, addition = playback.process(padded[start:start+BLOCK])
        pieces.append(voice)
        additions.append(addition)
    voice, addition = np.concatenate(pieces),np.concatenate(additions)
    np.testing.assert_array_equal(voice,np.pad(padded,(playback.delay_samples,0))[:len(padded)])
    return slip, voice, addition


def write_csv(path, headings, rows):
    with path.open("w",newline="",encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(headings)
        writer.writerows(rows)


def main():
    audio = OUT/"listen"
    audio.mkdir(parents=True,exist_ok=True)
    conditions = []
    engineering = []
    tones = {}
    # Hold estimated label arrival constant at 160 ms. Sweep the monitor buffer.
    for tone in range(1,5):
        source = clip(Path(f"data/tone_pilot/cmn-ma{tone}.mp3"))
        dry = np.pad(source,(0,6400))
        variants = [("clean",0,0,dry)]
        competitor_tone = rival("m","a",tone,"tone")[2]
        for kind, rendered_tone in [("same_tone",tone),("competitor",competitor_tone)]:
            masker = synthesize("m","a",rendered_tone)
            masker *= .5*np.linalg.norm(source)/np.linalg.norm(masker)
            for offset in OFFSETS:
                buffer = 160-offset
                slip, voice, added = simulate(source,masker,160,buffer)
                assert slip==offset*RATE//1000
                first = buffer*RATE//1000
                overlay = added[first:first+len(dry)]
                assert np.flatnonzero(overlay)[0]==slip+np.flatnonzero(masker)[0]
                np.testing.assert_allclose(voice[first:first+len(dry)],dry)
                db = 20*np.log10(np.linalg.norm(dry)/np.linalg.norm(overlay))
                assert abs(db-6.0206)<.001
                overlap = np.dot(overlay[:len(source)],overlay[:len(source)])/np.dot(overlay,overlay)
                variants.append((kind,offset,rendered_tone,dry+overlay))
                engineering.append([tone,kind,160,buffer,slip/RATE*1000,db,overlap])
        gain = .94/max(np.max(abs(v[3])) for v in variants)
        tones[tone] = gain
        conditions += [(tone,*v) for v in variants]
        dropped,_,added = simulate(source,masker,2000,0)
        assert dropped is None and not added.any()

    # Seven groups rotate the seven conditions over each of the four tokens.
    # Each listener hears each physical recording only once.
    keys = []
    for group in range(7):
        packet = audio/f"group_{group+1}"
        packet.mkdir(exist_ok=True)
        indices = [i*7+(group+i)%7 for i in range(4)]
        random.Random(210+group).shuffle(indices)
        for trial,index in enumerate(indices,1):
            tone,kind,offset,rendered,y = conditions[index]
            path = packet/f"{trial}.wav"
            wavfile.write(path,RATE,np.rint(y*tones[tone]*32767).astype("<i2"))
            rate,pcm = wavfile.read(path)
            assert rate==RATE and pcm.shape==y.shape and max(abs(pcm))<31000
            keys.append([group+1,trial,tone,kind,offset,rendered,
                         rival("m","a",tone,"tone")[2],tones[tone]])
        write_csv(packet/"response.csv",["trial","heard_tone_1_to_4","effort_1_to_5"],
                  [[t,"",""] for t in range(1,5)])
        (packet/"instructions.txt").write_text(
            "保持同一音量。按编号播放，每段听一次。记录先听到的 ma 的声调及费力度，1 为轻松、5 为很费力。只做一组。\n",
            encoding="utf-8")
    assert len({(row[2],row[3],row[4]) for row in keys})==28
    write_csv(OUT/"key.csv",["group","trial","target_tone","condition","offset_ms",
                            "rendered_tone","predicted_rival_tone","output_gain"],keys)
    write_csv(OUT/"timing.csv",["target_tone","condition","simulated_ready_ms","buffer_ms",
                              "measured_offset_ms","target_to_masker_db","mask_energy_during_token"],engineering)
    key = {(g,t):dict(condition=kind,offset_ms=offset,target_tone=tone,predicted_rival_tone=rival_tone)
           for g,t,tone,kind,offset,_,rival_tone,_ in keys}
    for expected in ("target_tone","predicted_rival_tone"):
        submissions = [(g,[dict(trial=t,heard_tone_1_to_4=key[g,t][expected],effort_1_to_5=3)
                           for t in range(1,5)]) for g in range(1,8)]
        stats = list(score(key,submissions))
        assert len(stats)==28
        assert all(row[3:6]==([1,1,0] if expected=="target_tone" else [1,0,1]) for row in stats)
    print(f"Validated {len(keys)} WAVs and {len(engineering)} timings")


if __name__=="__main__":
    main()
