"""Compare handoff rules in a simulated store with three non-overlapping cameras.

This checks the matching logic where the truth is known. The people, clothing
vectors and walking times are invented, so the results say nothing about accuracy
on real cameras. Rules are chosen on one set of seeds and scored on another.
"""
import argparse
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path

import numpy as np

from selfwatch_v2.overlap_memory import Sighting
from selfwatch_v2.route_memory import RouteMemory, RoutePolicy, fit_routes, routes_to_json
from selfwatch_v2.transit_memory import TransitMemory, TransitPolicy

WALK = {("a", "b"): (12., 2.), ("b", "c"): (8., 1.5), ("a", "c"): (25., 4.)}


def unit(v):
    return v/np.linalg.norm(v)


def store(seed, people=60, outfits=12, minutes=6, variety=.45):
    """Visits as (person, camera, enter, leave) plus one clothing vector per person."""
    rng = np.random.default_rng(seed)
    styles = [unit(rng.normal(size=64)) for _ in range(outfits)]
    looks, visits = [], []
    for person in range(people):
        looks.append(unit(styles[rng.integers(outfits)]+variety*unit(rng.normal(size=64))))
        path = [("a", "b", "c"), ("a", "b"), ("a", "c"), ("b",), ("c",)][rng.choice(5, p=(.35, .2, .15, .15, .15))]
        t = rng.uniform(0, minutes*60)
        for i, camera in enumerate(path):
            if i:
                mean, spread = WALK[path[i-1], camera]
                t += max(1., rng.normal(mean, spread))
            stay = rng.uniform(3, 12)
            visits.append((person, camera, t, t+stay))
            t += stay
    return looks, visits, rng


def true_handoffs(visits):
    last, rows = {}, []
    for person, camera, enter, leave in sorted(visits, key=lambda v: (v[0], v[2])):
        if person in last:
            rows.append((last[person][0], camera, last[person][1], enter))
        last[person] = camera, leave
    return rows


def score(make, seeds, layout, step=.2, noise=.55):
    right = wrong = total = 0
    for seed in seeds:
        looks, visits, rng = store(seed, **layout)
        view = {(p, c): unit(looks[p]+noise*unit(rng.normal(size=64))) for p, c, *_ in visits}
        memory, truth, answers = make(), {}, {}
        for tick in np.arange(0, max(v[3] for v in visits)+step, step):
            rows = []
            for number, (person, camera, enter, leave) in enumerate(visits):
                if enter <= tick <= leave:
                    key = camera, "e", number
                    truth[key] = person
                    rows.append(Sighting(key, feature=unit(view[person, camera]+.2*unit(rng.normal(size=64)))))
            answers.update(memory.update(float(tick)+1e-3, rows))
        order = sorted(truth, key=lambda k: visits[k[2]][2])
        for i, key in enumerate(order):
            earlier = [k for k in order[:i]]
            same = [k for k in earlier if truth[k] == truth[key]]
            total += bool(same)
            matched = [k for k in earlier if answers[k] == answers[key]]
            if matched:
                good = truth[matched[-1]] == truth[key]
                right += good
                wrong += not good
    return dict(handoffs=total, correct=right, wrong=wrong, found=round(right/total, 3),
                reliable=round(right/(right+wrong), 3) if right+wrong else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crowded", action="store_true", help="More people, fewer distinct outfits")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    layout = dict(people=90, outfits=6, minutes=5, variety=.3) if args.crowded else {}
    training, development, held_out = range(100, 106), range(200, 204), range(300, 312)
    routes = fit_routes([row for seed in training for row in true_handoffs(store(seed, **layout)[1])])
    windows = {pair: (route.min_s, route.max_s) for pair, route in routes.items()}

    def old(cosine, margin):
        return lambda: TransitMemory(routes, TransitPolicy(cosine=cosine, margin=margin), route_windows=windows)

    def new(cosine, margin, weight):
        return lambda: RouteMemory(routes, RoutePolicy(cosine=cosine, margin=margin, route_weight=weight,
                                                       wait_score=cosine-.05))

    def choose(make, grid):
        """Most handoffs found among settings that are at least 90% reliable on development seeds."""
        rows = [(values, score(make(*values), development, layout)) for values in grid]
        safe = [r for r in rows if (r[1]["reliable"] or 0) >= .9] or [max(rows, key=lambda r: r[1]["reliable"] or 0)]
        return max(safe, key=lambda r: (r[1]["found"], r[1]["reliable"]))

    cosines, margins = (.55, .64, .73), (.02, .05, .1)
    report = dict(note="Simulation only; not real-camera accuracy", layout=layout, routes=routes_to_json(routes), rules={})
    for name, make, grid in (("previous rules", old, product(cosines, margins)),
                             ("new, appearance only", new, product(cosines, margins, (0.,))),
                             ("new, with walking time", new, product(cosines, margins, (.02, .05)))):
        values, development_score = choose(make, list(grid))
        report["rules"][name] = dict(chosen=values, development=development_score, held_out=score(make(*values), held_out, layout))
        print(name, values, report["rules"][name]["held_out"], flush=True)
    report["default_policy"] = dict(asdict(RoutePolicy()), held_out=score(lambda: RouteMemory(routes), held_out, layout))
    print("default policy", report["default_policy"]["held_out"])
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
