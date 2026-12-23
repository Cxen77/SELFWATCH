"""Can SOLIDER Swin-S be made fast enough for live use without new software?

Compares the mirrored-copy setting on real MOT17 person crops: time per batch, and
how often a crop's nearest other crop shows the same person. A small sanity check
on one sequence, not a ReID benchmark.
"""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from selfwatch_v2.solider import SoliderExtractor


def crops(root, sequence, people=20, each=8):
    rows = np.loadtxt(root/sequence/"gt/gt.txt", delimiter=",")
    rows = rows[(rows[:, 6] == 1) & (rows[:, 7] == 1) & (rows[:, 8] >= .6) & (rows[:, 5] >= 120)]
    video = cv2.VideoCapture(str(root/f"{sequence}.mp4"))
    rows = rows[rows[:, 0] <= video.get(cv2.CAP_PROP_FRAME_COUNT)]  # the clip may be shorter than the labels
    rows[:, 2:6] *= video.get(cv2.CAP_PROP_FRAME_WIDTH)/1920  # MOT17 labels are for 1920-wide frames
    wanted, chosen = {}, 0
    for person in sorted(set(rows[:, 1].astype(int))):
        own = rows[rows[:, 1] == person]
        if len(own) >= each*10 and chosen < people:
            chosen += 1  # samples far apart in time
            for row in own[np.linspace(0, len(own)-1, each).astype(int)]:
                wanted.setdefault(int(row[0]), []).append((person, row[2:6]))
    images, labels, frame = [], [], 0
    while wanted:
        ok, image = video.read()
        frame += 1
        if not ok:
            break
        for person, (x, y, w, h) in wanted.pop(frame, ()):
            cut = image[max(int(y), 0):int(y+h), max(int(x), 0):int(x+w)]
            if cut.size:
                images.append(cv2.resize(cut, (128, 384)))
                labels.append(person)
    video.release()
    return images, np.array(labels)


def same_person_rate(vectors, labels):
    scores = vectors@vectors.T
    np.fill_diagonal(scores, -1)
    return float((labels[scores.argmax(1)] == labels).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/mot17-continuity-v1"))
    parser.add_argument("--sequence", default="MOT17-09-FRCNN")
    parser.add_argument("--weights", type=Path, default=Path("weights/osnet/solider_swin_s_market.pth"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    images, labels = crops(args.root, args.sequence)
    report = dict(gpu=torch.cuda.get_device_name(0), sequence=args.sequence, crops=len(images), people=len(set(labels.tolist())),
                  note="FP16, synchronized; sanity check on one sequence", results={})
    for name, flip in (("mirrored", True), ("plain", False)):
        model = SoliderExtractor(args.weights, flip=flip)
        vectors = np.concatenate([model.extract_batch(images[i:i+16]) for i in range(0, len(images), 16)])
        timing = {}
        for batch in (1, 4, 8, 16):
            times = []
            for _ in range(25):
                torch.cuda.synchronize()
                start = time.perf_counter()
                model.extract_batch(images[:batch])
                torch.cuda.synchronize()
                times.append((time.perf_counter()-start)*1000)
            timing[batch] = round(float(np.median(times[5:])), 1)
        report["results"][name] = dict(latency_ms_p50=timing, nearest_is_same_person=round(same_person_rate(vectors, labels), 4))
        del model
        torch.cuda.empty_cache()
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
