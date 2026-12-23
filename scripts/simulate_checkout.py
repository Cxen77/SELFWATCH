"""Run simulated shopping days through custody and till reconciliation. Bookkeeping check only."""
import argparse
import json
from pathlib import Path

from selfwatch_v2.pos_simulator import simulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    total, days = {}, []
    for seed in range(args.days):
        day = simulate(1000+seed)
        days.append(day)
        for kind, row in day["by_case"].items():
            for status, count in row.items():
                total.setdefault(kind, {})[status] = total.setdefault(kind, {}).get(status, 0)+count
    report = dict(note="Simulated; not camera accuracy", days=args.days, items=sum(d["items"] for d in days),
                  wrong=sum(d["wrong"] for d in days), late_corrections=sum(d["late_corrections"] for d in days), by_case=total)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
