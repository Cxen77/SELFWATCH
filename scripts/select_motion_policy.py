"""Freeze one motion policy from development replays before held-out scoring.

Rule: greatest sum of IDF1 and HOTA over the supplied 30 and 10 FPS development
replays of one perception cache. Ties prefer fewer ID switches, then case name.
"""
import argparse
import json
from pathlib import Path

from selfwatch_v2.mot_continuity import MOTION_CASES, digest

SOURCES = ("config.py", *(f"selfwatch_v2/{name}.py" for name in (
    "contracts", "identity", "motion_guard", "mot_continuity", "mot_metrics", "pipeline", "tracking")))


def select(reports):
    cases = set.intersection(*(set(r["results"]) for r in reports)) & set(MOTION_CASES)
    if not cases:
        raise ValueError("No motion case is present in every development replay")

    def key(case):
        rows = [r["results"][case]["summary"] for r in reports]
        return (-sum(row["IDF1"]+row["HOTA"] for row in rows), sum(row["IDSW"] for row in rows), case)
    return min(cases, key=key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studies", type=Path, nargs="+", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.cache/"cache.json").read_text())
    reports = [json.loads((study/"results.json").read_text()) for study in args.studies]
    if any(r["role"] != "development" or r["cache_sha256"] != digest(args.cache/"cache.json") for r in reports):
        raise ValueError("Selection requires development replays of this cache")
    if sorted(r["stride"] for r in reports) != [1, 3]:
        raise ValueError("Selection requires one 30 FPS and one 10 FPS replay")
    signature = {key: config[key] for key in ("input_wh", "detector_imgsz", "detector_confidence", "feature_policy")}
    signature.update(detector_sha256=config["detector"]["sha256"], reid_sha256=config["reid"]["sha256"])
    policy = dict(schema_version=1, selected_case=select(reports), rule=" ".join(__doc__.split()),
                  development_reports={s.as_posix(): digest(s/"results.json") for s in args.studies},
                  perception_signature=signature, tracker_sources={path: digest(path) for path in SOURCES})
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(policy, out, indent=2)
    print("Frozen selected case:", policy["selected_case"])


if __name__ == "__main__":
    main()
