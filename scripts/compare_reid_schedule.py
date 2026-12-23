"""Does the live ReID schedule cost identity accuracy? One variable, same detections.

Replays cached MOT17 detections through the live tracker three times: with every
eligible embedding, with only those the live schedule would compute, and with
none. The schedule is the real AppearanceEncoder code; only the network is
replaced by a lookup in the cache. Both sequences were used before to choose and
score trackers, so this is a diagnostic, not a fresh evaluation.
"""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path

import numpy as np

from selfwatch_v2.appearance import AppearanceEncoder
from selfwatch_v2.identity import SharedIdentity
from selfwatch_v2.identity_study import restore
from selfwatch_v2.mot_continuity import build_tracker, dataset, strided_truth
from selfwatch_v2.mot_metrics import evaluate_mot
from selfwatch_v2.motion_guard import LIVE_POLICY
from selfwatch_v2.pipeline import commit_identity

CACHES = {"MOT17-02-FRCNN": "runs/mot17-continuity-cache-dev-v1", "MOT17-09-FRCNN": "runs/mot17-continuity-cache-eval-v1"}


class Lookup:
    """Stands in for the network: the schedule decides, the cache supplies."""
    def extract_batch(self, crops):
        return [None]*len(crops)


def scheduler(refresh_s):
    encoder = AppearanceEncoder.__new__(AppearanceEncoder)
    encoder.extractor, encoder.input_hw, encoder.batch_buckets = Lookup(), (256, 128), False
    encoder.refresh_s, encoder.states, encoder.attention = refresh_s, {}, {}
    return encoder


def run(root, sequence, stride, arm, refresh_s, output, policy=LIVE_POLICY):
    setting, _ = dataset(root, sequence)
    cache = Path(CACHES[sequence])
    features = np.load(cache/"features.npz", allow_pickle=False)
    truth, frames = root, setting["frames"]
    if stride > 1:
        truth, frames = strided_truth(root, sequence, frames, stride, output)
    tracker, identity, schedule = build_tracker(policy), SharedIdentity(allow_overlap=True), scheduler(refresh_s)
    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    path = output/"trackers"/arm/"data"/f"{sequence}.txt"
    path.parent.mkdir(parents=True)
    used = eligible = swaps = 0
    with path.open("w", encoding="utf-8") as out:
        for index, line in enumerate((cache/"perception.jsonl").open(encoding="utf-8"), 1):
            if (index-1) % stride:
                continue
            observation = restore(json.loads(line)["observation"])
            cached = {i: features[f"{index}:{i}"] for i in range(len(observation.instances)) if f"{index}:{i}" in features}
            tracks = tracker.preview(observation.frame, observation.instances)
            if arm == "every_frame":
                vectors = cached
            elif arm == "none":
                vectors = {}
            else:
                wanted = schedule.extract(observation, blank, tracks)[0]
                vectors = {i: cached[i] for i in wanted if i in cached}
            used, eligible = used+len(vectors), eligible+len(cached)
            with redirect_stdout(io.StringIO()):
                tracks, _ = commit_identity(observation, None, tracker, tracks, vectors, identity)
            swaps += tracker.continuity_audit.get("crossing_swaps", 0)
            for track in tracks:
                if track.get("status", "observed") != "observed" or track.get("visual_suppressed"):
                    continue
                person = observation.instances[track["instance_index"]]
                x1, y1, x2, y2 = [v*1.5 for v in person.box_xyxy]
                out.write(f"{(index-1)//stride+1},{track['global_id']},{x1:.6f},{y1:.6f},{x2-x1:.6f},{y2-y1:.6f},{person.score:.6f},-1,-1,-1\n")
    tracker.close()
    features.close()
    summary = evaluate_mot(truth, output/"trackers", sequence, frames, arm)["summary"]
    return dict(summary, embeddings_used=used, embeddings_available=eligible, crossing_swaps=swaps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/mot17-continuity-native-v1"))
    parser.add_argument("--policies", nargs="+", help="Compare tracker policies on MOT17-02 only, every-frame and scheduled")
    parser.add_argument("--sequences", nargs="+", default=["MOT17-02-FRCNN"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.policies:
        rows = []
        for sequence in args.sequences:
            for stride in (1, 3):
                for policy in args.policies:
                    for arm in ("every_frame", "scheduled"):
                        row = run(args.dataset, sequence, stride, arm, .5, args.output/f"{sequence}-s{stride}-{policy}-{arm}", policy)
                        rows.append(dict(sequence=sequence, source_fps=30/stride, policy=policy, arm=arm, **row))
                        print(sequence[:8], f"{30//stride} FPS", policy, arm, {k: round(row[k], 3) for k in ("IDSW", "IDF1", "HOTA", "AssA", "crossing_swaps")}, flush=True)
                        (args.output/"results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        return
    report = dict(tracker=LIVE_POLICY, note="Diagnostic on previously used sequences", results=[])
    for sequence in CACHES:
        for stride in (1, 3):
            for arm, refresh in (("every_frame", None), ("scheduled", .5), ("scheduled_fast", .2), ("none", None)):
                row = run(args.dataset, sequence, stride, arm, refresh or .5, args.output/f"{sequence}-s{stride}-{arm}")
                report["results"].append(dict(sequence=sequence, source_fps=30/stride, arm=arm, refresh_s=refresh, **row))
                print(sequence, f"{30//stride} FPS", arm, json.dumps(row), flush=True)
                (args.output/"results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
