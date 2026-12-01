"""Build offline blinded packets and score returned transcripts."""
import csv
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

OUT = Path("results/mandarin_cues")
ROOT = Path("results/mandarin_listening")
CONDITIONS = ("attenuation", "delay_control", "stop_keyword")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def build():
    from three_speaker_pilot import DATA
    speakers = ("A11", "A12", "A13")
    labels = [sorted((DATA/s).glob("*.trn"))[1:] for s in speakers]
    targets = {int(row["scene"]): row["character"] for row in read(OUT/"events.csv")
               if row["cue"]=="stop" and row["local"]=="True"}
    ROOT.mkdir(parents=True,exist_ok=True)
    key = []
    for group in range(3):
        packet = ROOT/f"group_{group+1}"
        packet.mkdir(exist_ok=True)
        trials = []
        for trial, scene in enumerate((group%2, 1-group%2),1):
            condition = CONDITIONS[(group+scene)%3]
            name = condition+("_scene1" if scene else "")+".wav"
            shutil.copyfile(OUT/name,packet/f"{trial}.wav")
            # Use three explicit speaker tags tied to the assigned listening voice.
            keywords = []
            for i,bank in enumerate(labels):
                words = bank[scene].read_text(encoding="utf-8").splitlines()[0].split()
                keywords.append(targets[scene] if i==1 else next(w for w in words if len(w)>=2))
                reference = bank[0].with_suffix(".mp3")
                shutil.copyfile(reference,packet/f"voice_{'ABC'[i]}.mp3")
            key.append([group+1,trial,scene,condition,*keywords])
            trials.append(["",group+1,trial,"","","",""])
        write(packet/"response.csv",["listener","group","trial","A","B","C","load_1_to_5"],trials)
        (packet/"instructions.txt").write_text(
            "先听三段 voice_A/B/C 人物参考。每题播放一次，按人物分别写下听到的话。\n"
            "使用同一设备和播放音量，听不到的留空。每题填写听辨费力程度，1 为轻松，5 为非常费力。\n"
            "同一个人只做一组。填写同一匿名编号，交回 response.csv。\n"
            "录音来自清华大学 THCHS-30，Apache 2.0。https://www.openslr.org/18/\n",encoding="utf-8")
    write(ROOT/"key.csv",["group","trial","scene","condition","A","B","C"],key)


def score(files):
    key = {(r["group"],r["trial"]):r for r in read(ROOT/"key.csv")}
    counts = defaultdict(lambda: [0,0])
    seen, groups = set(), {}
    loads = defaultdict(list)
    for path in files:
        for row in read(path):
            listener, group, trial = (row[k].strip() for k in ("listener","group","trial"))
            id_ = (listener, trial)
            if not listener or id_ in seen or groups.setdefault(listener,group)!=group:
                raise ValueError("Require anonymous unique listener, one group and one row per trial")
            ref = key[group,trial]
            load = int(row["load_1_to_5"])
            if not 1<=load<=5:
                raise ValueError("Load must be 1-5")
            seen.add(id_)
            loads[ref["condition"]].append(load)
            for person in "ABC":
                answer = re.sub(r"[^\u3400-\u9fff]", "", row[person])
                tally = counts[ref["condition"],person]
                tally[0] += int(ref[person] in answer)
                tally[1] += 1
    if any((listener,str(trial)) not in seen for listener in groups for trial in (1,2)):
        raise ValueError("Both trials are required for each listener")
    return [(c,p,correct,total,sum(loads[c])/len(loads[c]))
            for (c,p),(correct,total) in sorted(counts.items())]


def check():
    key = read(ROOT/"key.csv")
    assert len({(r["condition"],r["scene"]) for r in key})==6
    for perfect in (True,False):
        path = ROOT/"simulation.csv"
        write(path,["listener","group","trial","A","B","C","load_1_to_5"],
              [[r["group"],r["group"],r["trial"],*[r[p] if perfect else "" for p in "ABC"],3] for r in key])
        result = score([path])
        assert len(result)==9 and all(n==(2 if perfect else 0) and d==2 and load==3
                                      for _,_,n,d,load in result)
        path.unlink()
    print("PASS: all 6 sentence/condition combinations, all-correct and blank scoring")


if __name__=="__main__":
    if len(sys.argv)==1:
        build()
        check()
    else:
        write(ROOT/"keyword_scores.csv",["condition","person","hits","trials","mean_load"],
              score([Path(p) for p in sys.argv[1:]]))
