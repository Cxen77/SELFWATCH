"""Stream MOT17 frames into a running portal as live cameras and measure smoothness.

Uses the same HTTP calls as the page: JPEG posts in, state polls and image
downloads out. Reports processed FPS, capture-to-result age, dropped frames and
how often a viewer would see a new picture. Start the portal first.
"""
import argparse
import http.client
import json
from pathlib import Path
import threading
import time
from urllib.parse import urlsplit


LOCAL = threading.local()


def call(base, path, body=None, headers=None):
    """One reused connection per thread, as a browser does."""
    if getattr(LOCAL, "connection", None) is None:
        LOCAL.connection = http.client.HTTPConnection(urlsplit(base).netloc, timeout=30)
    try:
        LOCAL.connection.request("POST" if body is not None else "GET", path, body, headers or {})
        response = LOCAL.connection.getresponse()
        payload = response.read()
    except (OSError, http.client.HTTPException) as error:
        LOCAL.connection.close()
        raise OSError(f"{path}: {error!r}") from error
    if response.status >= 400:
        raise OSError(f"{path}: HTTP {response.status} {payload[:200]!r}")
    return response.status, payload, response.headers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--cameras", type=int, default=1, choices=(1, 2, 3))
    parser.add_argument("--rate", type=float, default=15, help="Frames per second sent by each camera")
    parser.add_argument("--seconds", type=float, default=12)
    parser.add_argument("--retain", type=int, default=10, help="Rolling window in minutes; 0 uses the frame limit")
    parser.add_argument("--mode", choices=("fast", "balanced", "detailed"), default="fast")
    args = parser.parse_args()
    import cv2
    base = f"http://127.0.0.1:{args.port}"
    token = json.loads(call(base, "/api/bootstrap")[1])["token"]
    headers = {"X-Selfwatch-Token": token, "Content-Type": "application/json"}
    folder = Path("datasets/mot17-continuity-native-v1/MOT17-09-FRCNN/img1")
    frames = []
    for i in range(1, 526, max(1, round(30/args.rate))):
        image = cv2.resize(cv2.imread(str(folder/f"{i:06d}.jpg")), (1280, 720))
        frames.append(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())
    names = [f"cam{i+1}" for i in range(args.cameras)]
    spec = dict(kind="browser", cameras=names, max_frames=3000, retain_minutes=args.retain, performance=args.mode, pose=args.mode != "fast")
    run = json.loads(call(base, "/api/start", json.dumps(spec).encode(), headers)[1])["run_id"]
    stop = threading.Event()

    def send(name, offset):
        due, index = time.perf_counter(), offset
        while not stop.is_set():
            try:
                call(base, f"/api/frame?run_id={run}&camera={name}", frames[index % len(frames)],
                     {"X-Selfwatch-Token": token, "Content-Type": "image/jpeg"})
            except OSError:
                if stop.is_set():
                    return
            index, due = index+1, due+1/args.rate
            time.sleep(max(0, due-time.perf_counter()))

    senders = [threading.Thread(target=send, args=(n, 40*i), daemon=True) for i, n in enumerate(names)]
    for sender in senders:
        sender.start()
    revision, shown, ages, begin, state = "", {n: [] for n in names}, [], None, {}
    try:
        deadline = time.perf_counter()+120
        while time.perf_counter() < (begin+args.seconds if begin else deadline):
            status, body, info = call(base, "/api/state"+(f"?since={revision}" if revision else ""))
            if status == 200:
                revision, state = info["X-Selfwatch-Revision"], json.loads(body)
                if state["status"] == "failed":
                    raise RuntimeError(state["error"])
                if state["processed"] > 10 and begin is None:
                    begin = time.perf_counter()
                for name, record in state["latest"].items():
                    if begin and (not shown[name] or shown[name][-1][1] != record["image_url"]):
                        call(base, record["image_url"])
                        shown[name].append((time.perf_counter(), record["image_url"]))
                if begin and state.get("frame_age_ms"):
                    ages.append(state["frame_age_ms"])
            time.sleep(.025)
    finally:
        stop.set()
        call(base, "/api/stop", b"{}", headers)
    if begin is None:
        raise RuntimeError("The portal produced no frames")
    gaps = sorted(b[0]-a[0] for rows in shown.values() for a, b in zip(rows, rows[1:]))
    ages.sort()
    print(json.dumps(dict(cameras=args.cameras, sent_fps_per_camera=args.rate, mode=args.mode,
        processed_fps=state["fps"], viewer_updates_per_s={n: round((len(r)-1)/(r[-1][0]-r[0][0]), 1) for n, r in shown.items()},
        viewer_gap_ms=dict(p50=round(gaps[len(gaps)//2]*1000), p95=round(gaps[int(.95*len(gaps))]*1000), max=round(gaps[-1]*1000)),
        result_age_ms=dict(p50=ages[len(ages)//2], p95=ages[int(.95*len(ages))]),
        dropped=state["dropped_live_frames"], processed=state["processed"])))


if __name__ == "__main__":
    main()
