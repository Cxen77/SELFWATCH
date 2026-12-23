"""Run one video through a running portal and report custody and speed.

Shows that custody runs end to end on real video. It is not an accuracy measurement:
nothing here knows who truly held what.
"""
import argparse
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request


def call(base, path, token=None, body=None, raw=None):
    headers = {"X-Selfwatch-Token": token} if token else {}
    data = raw
    if body is not None:
        data, headers["Content-Type"] = json.dumps(body).encode(), "application/json"
    elif raw is not None:
        headers["Content-Type"] = "application/octet-stream"
    with urllib.request.urlopen(urllib.request.Request(base+path, data=data, headers=headers), timeout=120) as response:
        return json.loads(response.read() or b"{}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--portal", default="http://127.0.0.1:8790")
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--mode", choices=("balanced", "detailed"), default="balanced")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    token = call(args.portal, "/api/bootstrap")["token"]
    upload = call(args.portal, "/api/upload?name="+urllib.parse.quote(args.video.name), token, raw=args.video.read_bytes())
    run = call(args.portal, "/api/start", token, dict(kind="videos", max_frames=args.frames, retain_minutes=0, performance=args.mode,
               pose=True, rotation="off", upload_ids=[upload["id"]], offsets_s=[0], cameras=[], camera_indices=[]))
    speeds, stages, state = [], {}, {}
    while True:
        time.sleep(.5)
        state = call(args.portal, "/api/state")
        if state.get("run_id") != run["run_id"] or state["status"] not in ("loading", "running", "paused", "stopping"):
            break
        if state.get("fps", {}).get("total"):
            speeds.append(state["fps"]["total"])
            stages = state["stage_mean_ms"]
    custody = state.get("custody") or {}
    report = dict(video=args.video.name, mode=args.mode, run_id=run["run_id"], frames=state.get("processed"), status=state.get("status"),
                  error=state.get("error"), fps_median=sorted(speeds)[len(speeds)//2] if speeds else None, stage_mean_ms=stages,
                  ledger_events=custody.get("evidence"), holdings=custody.get("holdings"),
                  note="Everyday objects from the general detector; not an accuracy measurement")
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
