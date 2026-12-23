"""How well can a person's position be predicted a moment ahead? (Stage 9 baseline)

Uses the official MOT17 pedestrian tracks. Three causal rules: stay where you
are, keep the speed of the last 0.1 s, keep the average speed of the last second.
Error is the distance between predicted and true box centre, in person heights.
"""
import argparse
import json
from pathlib import Path
import statistics

import numpy as np


def tracks(path):
    rows = {}
    for line in path.read_text().splitlines():
        frame, person, x, y, w, h, keep, kind, *_ = map(float, line.split(","))
        if keep and kind == 1:
            rows.setdefault(int(person), {})[int(frame)] = (x+w/2, y+h/2, h)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/mot17-continuity-native-v1"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = dict(note="Ground-truth tracks, 30 FPS, predictions made every 10th frame", results=[])
    for sequence in ("MOT17-02-FRCNN", "MOT17-09-FRCNN"):
        errors = {}
        for person in tracks(args.dataset/sequence/"gt"/"gt.txt").values():
            for now in range(min(person)+30, max(person), 10):
                past = [person.get(now-k) for k in range(30, -1, -3)]
                if any(p is None for p in past):
                    continue
                x, y, height = past[-1]
                times = np.arange(-1., .01, .1)
                slow = np.polyfit(times, [p[0] for p in past], 1)[0], np.polyfit(times, [p[1] for p in past], 1)[0]
                fast = (x-past[-2][0])/.1, (y-past[-2][1])/.1
                for ahead in (.5, 1., 2.):
                    target = person.get(now+round(ahead*30))
                    if target is None:
                        continue
                    for rule, (vx, vy) in (("stay", (0, 0)), ("last_step_speed", fast), ("one_second_speed", slow)):
                        miss = np.hypot(x+vx*ahead-target[0], y+vy*ahead-target[1])/height
                        errors.setdefault((ahead, rule), []).append(float(miss))
        for (ahead, rule), values in sorted(errors.items()):
            row = dict(sequence=sequence, ahead_s=ahead, rule=rule, samples=len(values),
                       median=round(statistics.median(values), 3), p90=round(float(np.percentile(values, 90)), 3))
            report["results"].append(row)
            print(json.dumps(row), flush=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
