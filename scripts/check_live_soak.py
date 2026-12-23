"""Check that a continuous live session stops growing once its window is full.

Starts its own portal with a one-minute window (the page offers 5, 10 and 30),
streams simulated cameras through check_live_feed, and samples memory and disk.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.request

LAUNCH = "import sys, selfwatch_v2.studio as s; s.RETAIN_MINUTES=(0,1); sys.argv=['studio']+sys.argv[1:]; s.main()"


def gpu():
    fields = "temperature.gpu,clocks.sm,power.draw,utilization.gpu,clocks_event_reasons.active"
    row = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return dict(zip(("temp_c", "clock_mhz", "power_w", "util", "limit_flags"), (v.strip() for v in row.split(","))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8790)
    parser.add_argument("--cameras", type=int, default=3)
    parser.add_argument("--rate", type=float, default=15)
    parser.add_argument("--seconds", type=float, default=150)
    parser.add_argument("--retain", type=int, default=1, choices=(0, 1), help="0 runs the old frame-limit mode for comparison")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import psutil
    portal = subprocess.Popen([sys.executable, "-c", LAUNCH, "--port", str(args.port), "--alias-port", "0"],
        stderr=args.output.with_suffix(".log").open("w", encoding="utf-8"))
    state = lambda: json.load(urllib.request.urlopen(f"http://127.0.0.1:{args.port}/api/state", timeout=10))
    samples, done = [], threading.Event()

    def sample():
        begin = time.monotonic()
        own = {}
        psutil.cpu_percent()
        while not done.wait(10):
            try:
                now = state()
                folder = Path("runs")/now["run_id"]
                tree = [psutil.Process(portal.pid)]+psutil.Process(portal.pid).children(recursive=True)
                busy = psutil.cpu_percent()
                spent = {p.pid: sum(p.cpu_times()[:2]) for p in tree}
                portal_cores = round(sum(v-own.get(k, v) for k, v in spent.items())/10, 2)
                own.clear()
                own.update(spent)
                samples.append(dict(at_s=round(time.monotonic()-begin), status=now["status"], processed=now["processed"], fps=now["fps"]["total"],
                    age_ms=now["frame_age_ms"], stages=now["stage_mean_ms"], gpu=gpu(),
                    cpu_percent=busy, cpu_mhz=psutil.cpu_freq().current, portal_cores=portal_cores, ram_free_mib=psutil.virtual_memory().available >> 20,
                    ram_mib=round(sum(p.memory_info().rss for p in tree)/2**20),
                    images=len(list((folder/"images").iterdir())),
                    database_mib=round(sum(p.stat().st_size for p in folder.glob("observations.sqlite*"))/2**20, 1)))
                print(json.dumps(samples[-1]), flush=True)
            except (OSError, KeyError, psutil.Error):
                continue
    try:
        for _ in range(120):
            try:
                state()
                break
            except OSError:
                time.sleep(.5)
        threading.Thread(target=sample, daemon=True).start()
        feed = subprocess.run([sys.executable, "-m", "scripts.check_live_feed", "--port", str(args.port), "--cameras", str(args.cameras),
            "--rate", str(args.rate), "--seconds", str(args.seconds), "--retain", str(args.retain)], check=True, stdout=subprocess.PIPE, text=True).stdout
        stopping = time.monotonic()
        while (final := state())["status"] == "stopping":
            time.sleep(.25)
        done.set()
        folder = Path("runs")/final["run_id"]
        frames = json.loads((folder/"data.json").read_text(encoding="utf-8"))["frames"]
        result = dict(run_id=final["run_id"], status=final["status"], error=final["error"], save_s=round(time.monotonic()-stopping, 1),
            saved_frames=len(frames), window_s=round(frames[-1]["frame"]["captured_at_s"]-frames[0]["frame"]["captured_at_s"], 1),
            data_mib=round((folder/"data.json").stat().st_size/2**20, 1),
            missing_images=sum(not (folder/f["image"]).is_file() for f in frames), feed=json.loads(feed), samples=samples)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k != "samples"}))
    finally:
        done.set()
        portal.terminate()  # only the portal this script started
        portal.wait(timeout=20)


if __name__ == "__main__":
    main()
