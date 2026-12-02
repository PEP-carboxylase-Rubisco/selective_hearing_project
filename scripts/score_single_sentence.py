"""Summarize one blind listening response against its matching group key."""
import argparse
import csv
from pathlib import Path
import re
from statistics import mean
import sys
from collections import defaultdict


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def han(text):
    return re.sub(r"[^\u3400-\u9fff]", "", text)


def edit_distance(reference, answer):
    last = list(range(len(answer)+1))
    for i, expected in enumerate(reference, 1):
        row = [i]
        for j, actual in enumerate(answer, 1):
            row.append(min(last[j]+1, row[-1]+1, last[j-1]+(expected!=actual)))
        last = row
    return last[-1]


def score(keys, group, responses):
    expected = {r["trial"]:r for r in keys if int(r["group"])==group}
    if len(responses)!=len(expected) or set(r["trial"] for r in responses)!=set(expected):
        raise ValueError("Complete each trial of the assigned group once")
    summary = defaultdict(list)
    for row in responses:
        key = expected[row["trial"]]
        reference = han(key["reference"])
        answer = han(row["transcript"])
        understood = int(row["idea_understood"])
        comfort = int(row["comfort_1_to_5"])
        if understood not in (0,1) or not 1<=comfort<=5:
            raise ValueError("Use 0/1 for understanding and 1–5 for comfort")
        summary[key["condition"]].append(
            (edit_distance(reference,answer),len(reference),understood,comfort))
    return [(condition,len(items),sum(r[0] for r in items)/sum(r[1] for r in items),
             sum(r[2] for r in items),mean(r[3] for r in items))
            for condition,items in sorted(summary.items())]


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key")
    parser.add_argument("group",type=int,choices=(1,2,3))
    parser.add_argument("response")
    args = parser.parse_args()
    rows = score(read_csv(args.key),args.group,read_csv(args.response))
    writer = csv.writer(sys.stdout)
    writer.writerow(["condition","trials","character_error_rate","idea_understood_count","mean_comfort"])
    writer.writerows(rows)
