"""Full-pipeline speed and identity at the live feed's frame rate, old vs new tracker.

Runs the app's models, scheduled ReID and storage work on every third MOT17
frame (10 FPS source time). Cases run in the given order; repeat them mirrored
(A B B A) so warm-up and thermal drift do not favour one. Camera capture and
browser drawing are not included. Run nothing else on the GPU meanwhile.
"""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import statistics
import time

import numpy as np

from selfwatch_v2.mot_continuity import build_tracker, dataset, frame_image, strided_truth


class NoPose:
    def refine(self, observation, image):
        return observation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence", default="MOT17-09-FRCNN")
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--trials", nargs="+", default=["baseline", "motion_birth40", "motion_birth40", "baseline"],
                        help="tracker case, optionally with :half for an FP16 detector")
    args = parser.parse_args()

    import cv2
    import torch
    from selfwatch_v2.identity import SharedIdentity
    from selfwatch_v2.mot_metrics import evaluate_mot
    from selfwatch_v2.pipeline import process
    from selfwatch_v2.store import ObservationStore
    from selfwatch_v2.studio import Studio

    root = Path("datasets/mot17-continuity-native-v1")
    setting, _ = dataset(root, args.sequence)
    args.output.mkdir(parents=True, exist_ok=False)
    truth, frames = strided_truth(root, args.sequence, setting["frames"], args.stride, args.output)
    images = [frame_image(root, args.sequence, i) for i in range(1, setting["frames"]+1, args.stride)]
    studio, report = Studio(Path.cwd(), reid_graph=True), []
    try:
        with redirect_stdout(io.StringIO()):
            models = studio._load_models(False)
        detector, encoder = models["detector"], models["appearance"]
        detector.include_masks = False
        for number, trial in enumerate(args.trials):
            case, _, option = trial.partition(":")
            detector.half = option == "half"
            detector.model.predictor = None  # precision is fixed when the predictor is built
            for frame, image in images[:5]:
                detector.predict(frame, image)
            encoder.states.clear()
            encoder.attention.clear()
            tracker, name = build_tracker(case), f"{number}-{case}"
            target = args.output/"trackers"/name/"data"/f"{args.sequence}.txt"
            target.parent.mkdir(parents=True)
            timings, gaps, crops = [], [], 0
            with redirect_stdout(io.StringIO()), target.open("w") as out, \
                    ObservationStore(args.output/f"{number}.sqlite") as store:
                start = last = time.perf_counter()
                for index, (observation, image, tracks, reasons, timing) in enumerate(process(
                        iter(images), detector, NoPose(), {args.sequence: tracker}, encoder,
                        SharedIdentity(allow_overlap=True), parallel=False), 1):
                    store.append(observation)
                    cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    now = time.perf_counter()
                    gaps.append((now-last)*1000)
                    last = now
                    timings.append(timing)
                    crops += sum(r["reason"] == "fresh_embedding" for r in reasons)
                    for t in tracks:
                        if t.get("visual_suppressed"):
                            continue
                        p = observation.instances[t["instance_index"]]
                        x1, y1, x2, y2 = (v*1.5 for v in p.box_xyxy)
                        out.write(f"{index},{t['global_id']},{x1:.3f},{y1:.3f},{x2-x1:.3f},{y2-y1:.3f},{p.score:.4f},-1,-1,-1\n")
                wall = time.perf_counter()-start
            tracker.close()
            row = dict(trial=trial, fps=len(timings)/wall, frame_ms_p50=float(np.percentile(gaps, 50)),
                       frame_ms_p95=float(np.percentile(gaps, 95)), frame_ms_max=max(gaps), fresh_embeddings=crops,
                       stage_ms={k: statistics.mean(t.get(k, 0) for t in timings) for k in
                                 ("detector_ms", "reid_ms", "cognitive_engine_ms", "association_ms")},
                       summary=evaluate_mot(truth, args.output/"trackers", args.sequence, frames, name)["summary"])
            report.append(row)
            s = row["summary"]
            print(f"{trial:22} FPS {row['fps']:5.1f} p50 {row['frame_ms_p50']:.0f} p95 {row['frame_ms_p95']:.0f} max {row['frame_ms_max']:.0f} ms",
                  {k: round(v, 1) for k, v in row["stage_ms"].items()}, "crops", crops,
                  f"IDSW {s['IDSW']} IDF1 {s['IDF1']:.3f} HOTA {s['HOTA']:.3f} recall {s['CLR_Re']:.3f}", flush=True)
    finally:
        studio.close()
    (args.output/"results.json").write_text(json.dumps(dict(
        sequence=args.sequence, source_fps=30/args.stride, frames=frames, gpu=torch.cuda.get_device_name(0),
        scope=" ".join(__doc__.split()), trials=report), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
