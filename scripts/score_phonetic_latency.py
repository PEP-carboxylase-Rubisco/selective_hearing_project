"""Score one completed CSV per anonymous listener, using GROUP:FILE arguments."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def score(key, submissions):
    counts = defaultdict(list)
    for group, responses in submissions:
        if sorted(int(r["trial"]) for r in responses) != [1,2,3,4]:
            raise ValueError("Each response file must contain trials 1 through 4 once")
        for response in responses:
            answer = int(response["heard_tone_1_to_4"])
            effort = int(response["effort_1_to_5"])
            if answer not in range(1,5) or effort not in range(1,6):
                raise ValueError("Tone must be 1–4 and effort must be 1–5")
            ref = key[group,int(response["trial"])]
            condition = ref["condition"]
            # Count choices of the same predeclared rival in all conditions.
            counts[condition,int(ref["offset_ms"]),int(ref["target_tone"])].append(
                (answer,effort,int(ref["predicted_rival_tone"])))
    for (condition,offset,tone), observations in sorted(counts.items()):
        yield [condition,offset,tone,len(observations),
               sum(answer==tone for answer,_,_ in observations),
               sum(answer==rival for answer,_,rival in observations),
               *[sum(answer==choice for answer,_,_ in observations) for choice in range(1,5)],
               mean(effort for _,effort,_ in observations)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key")
    parser.add_argument("submissions", nargs="+", metavar="GROUP:FILE")
    args = parser.parse_args()
    key = {(int(r["group"]),int(r["trial"])):r for r in read(args.key)}
    paths = [arg.split(":",1) for arg in args.submissions]
    if len({Path(path).resolve() for _,path in paths}) != len(paths):
        parser.error("Each response file can be used only once")
    import sys
    writer = csv.writer(sys.stdout)
    writer.writerow(["condition","offset_ms","target_tone","trials","correct","rival",
                     "heard_1","heard_2","heard_3","heard_4","mean_effort"])
    writer.writerows(score(key,[(int(group),read(path)) for group,path in paths]))


if __name__ == "__main__":
    main()
