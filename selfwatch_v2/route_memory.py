"""One ID across cameras that do not share a view.

A person who leaves camera A and appears on camera B is linked only when four
things agree: B is reachable from A, the walking time is plausible, the clothing
looks alike, and no other person explains the evidence nearly as well. Until
then the new track keeps its own ID and waits. All decisions are causal: past
outputs are never rewritten.

TransitMemory stays unchanged so the frozen Phase 4 experiments can be repeated.
"""
from dataclasses import asdict, dataclass
import math
import statistics

import numpy as np
from scipy.optimize import linear_sum_assignment

IMPOSSIBLE = 1e6


@dataclass(frozen=True)
class Route:
    """What is known about walking from one camera to another."""
    typical_s: float
    spread_s: float
    min_s: float
    max_s: float
    share: float = 1.              # fraction of departures that take this route
    entry_box: tuple | None = None  # where arrivals appear: x1, y1, x2, y2 in the caller's units
    via: tuple = ()                # cameras that must see the person on the way

    def __post_init__(self):
        if (not all(math.isfinite(v) for v in (self.typical_s, self.spread_s, self.min_s, self.max_s, self.share))
                or self.spread_s <= 0 or not 0 <= self.min_s <= self.typical_s <= self.max_s or not 0 < self.share <= 1):
            raise ValueError("Invalid route timing")
        if self.entry_box is not None and (len(self.entry_box) != 4 or self.entry_box[0] >= self.entry_box[2]
                                           or self.entry_box[1] >= self.entry_box[3]):
            raise ValueError("Invalid entry box")


@dataclass(frozen=True)
class RoutePolicy:
    cosine: float = .64         # appearance floor; route evidence cannot rescue a poor match
    margin: float = .05         # required lead over the next-best explanation
    wait_score: float = .60     # below this combined score, keep waiting
    confirmations: int = 2
    wait_s: float = 5.          # how long a new track stays open to a link
    route_weight: float = .03   # cosine units per unit of route log-evidence
    entry_penalty: float = .10
    missed_penalty: float = .10

    def __post_init__(self):
        if (not -1 <= self.cosine <= 1 or not 0 <= self.margin <= 2 or self.confirmations < 1 or self.wait_s <= 0
                or min(self.route_weight, self.entry_penalty, self.missed_penalty) < 0):
            raise ValueError("Invalid route policy")


@dataclass
class Owner:
    own_id: int
    gid: int
    born: float
    seen: float
    entry: tuple | None
    feature: np.ndarray | None
    open: bool = True
    proposal: tuple = (None, 0)


def route_evidence(route, gap_s):
    """Log-evidence (never positive) that this walking time fits the route; None when impossible."""
    if not route.min_s <= gap_s <= route.max_s:
        return None
    return -min(.5*((gap_s-route.typical_s)/route.spread_s)**2, 4.5)+math.log(route.share)


def fit_routes(handoffs, *, min_count=5, min_spread_s=.5, entry_margin=0.):
    """Estimate routes from labelled handoffs (source, destination, left_s, arrived_s[, entry_xy]).

    Use development footage only. Routes with too few examples are left out, so
    the matcher abstains there instead of trusting a guess.
    """
    groups, departures = {}, {}
    for source, destination, left, arrived, *entry in handoffs:
        if arrived < left:
            raise ValueError("Arrival precedes departure; these cameras overlap")
        groups.setdefault((source, destination), []).append((arrived-left, entry[0] if entry else None))
        departures[source] = departures.get(source, 0)+1
    routes = {}
    for pair, rows in groups.items():
        if len(rows) < min_count:
            continue
        times = [t for t, _ in rows]
        middle = statistics.median(times)
        spread = max(min_spread_s, 1.4826*statistics.median(abs(t-middle) for t in times))
        points = [p for _, p in rows if p is not None]
        box = None
        if len(points) == len(rows):
            xs, ys = zip(*points)
            box = (min(xs)-entry_margin, min(ys)-entry_margin, max(xs)+entry_margin, max(ys)+entry_margin)
            box = box if box[0] < box[2] and box[1] < box[3] else None
        routes[pair] = Route(middle, spread, max(0., min(min(times), middle-3*spread)), max(max(times), middle+3*spread),
                             len(rows)/departures[pair[0]], box)
    return routes


def routes_to_json(routes):
    return [dict(asdict(route), source=pair[0], destination=pair[1]) for pair, route in sorted(routes.items())]


def routes_from_json(rows):
    routes = {}
    for row in rows:
        values = dict(row)
        pair = values.pop("source"), values.pop("destination")
        if pair in routes:
            raise ValueError(f"Duplicate route {pair}")
        values["entry_box"] = tuple(values["entry_box"]) if values.get("entry_box") else None
        values["via"] = tuple(values.get("via", ()))
        routes[pair] = Route(**values)
    return routes


class RouteMemory:
    def __init__(self, routes, policy=RoutePolicy()):
        if not routes:
            raise ValueError("At least one camera route is required")
        self.routes, self.policy = dict(routes), policy
        self.keep_s = max(r.max_s for r in self.routes.values())+policy.wait_s
        self.owners, self.outages = {}, {}
        self.last, self.next_id, self.events = -math.inf, 0, []

    def update(self, timestamp, sightings, positions=None, unavailable=()):
        """Return {track key: person ID}. ``positions`` maps keys to entry coordinates;
        ``unavailable`` names cameras that are currently blind."""
        if timestamp <= self.last or not math.isfinite(timestamp):
            raise ValueError("Expected increasing capture bundles")
        active = {s.key: s.feature for s in sightings}
        if len(active) != len(sightings):
            raise ValueError("Duplicate local owner")
        self.last = timestamp
        for camera in unavailable:
            self.outages[camera] = timestamp
        self.owners = {k: o for k, o in self.owners.items() if timestamp-o.seen <= self.keep_s}
        for key in sorted(active):
            if key not in self.owners:
                self.next_id += 1
                self.owners[key] = Owner(self.next_id, self.next_id, timestamp, timestamp,
                                         (positions or {}).get(key), None)
        self._undo_conflicts(active, timestamp)
        accepted = self._decide(timestamp, active)
        for key, feature in active.items():
            owner = self.owners[key]
            target = accepted.get(key)
            if target is None:
                owner.proposal = (None, 0)
            else:
                count = owner.proposal[1]+1 if owner.proposal[0] == target else 1
                owner.proposal = target, count
                if count >= self.policy.confirmations:
                    self.events.append(dict(at_s=timestamp, kind="link", key=key, old_id=owner.gid, new_id=target))
                    owner.gid, owner.open = target, False
            if timestamp-owner.born > self.policy.wait_s:
                owner.open = False
            owner.seen = timestamp
            owner.feature = self._blend(owner.feature, feature)
        return {key: self.owners[key].gid for key in active}

    @staticmethod
    def _blend(old, new):
        if new is None:
            return old
        if old is None:
            return new
        if float(old @ new) < .5:  # likely another person covering this one
            return old
        mixed = .75*old+.25*new
        return mixed/np.linalg.norm(mixed)

    def _undo_conflicts(self, active, timestamp):
        """One person cannot be on two non-overlapping cameras. The earlier owner keeps the ID."""
        holders = {}
        for key in sorted(active, key=lambda k: (self.owners[k].gid != self.owners[k].own_id, self.owners[k].born, k)):
            owner = self.owners[key]
            if owner.gid in holders:
                self.events.append(dict(at_s=timestamp, kind="split", key=key, old_id=owner.gid, new_id=owner.own_id))
                owner.gid, owner.open, owner.proposal = owner.own_id, False, (None, 0)
            holders[owner.gid] = key

    def _score(self, key, owner, feature, gid, source_key, source):
        """Combined evidence for one explanation, or None when it is impossible."""
        route = self.routes.get((source_key[0], key[0]))
        if route is None or source.feature is None:
            return None
        evidence = route_evidence(route, owner.born-source.seen)
        if evidence is None:
            return None
        cosine = float(source.feature @ feature)
        if cosine < self.policy.cosine:
            return None
        score = cosine+self.policy.route_weight*evidence
        if route.entry_box and owner.entry is not None:
            x1, y1, x2, y2 = route.entry_box
            if not (x1 <= owner.entry[0] <= x2 and y1 <= owner.entry[1] <= y2):
                score -= self.policy.entry_penalty
        # The latest sighting is still at the source, so a working camera on the way missed them.
        if any(self.outages.get(camera, -math.inf) < source.seen for camera in route.via):
            score -= self.policy.missed_penalty
        return score

    def _decide(self, timestamp, active):
        latest = {}
        for key, owner in self.owners.items():
            if owner.gid not in latest or owner.seen > latest[owner.gid][1].seen:
                latest[owner.gid] = key, owner
        present = {self.owners[key].gid for key in active}
        waiting = [key for key in sorted(active) if self.owners[key].open and active[key] is not None
                   and timestamp-self.owners[key].born <= self.policy.wait_s]
        absent = sorted(gid for gid in latest if gid not in present)
        if not waiting or not absent:
            return {}
        table = np.full((len(waiting), len(absent)), -IMPOSSIBLE)
        for i, key in enumerate(waiting):
            for j, gid in enumerate(absent):
                score = self._score(key, self.owners[key], active[key], gid, *latest[gid])
                if score is not None:
                    table[i, j] = score
        # Every track also has its own private "nobody known yet" option.
        stay = np.full((len(waiting), len(waiting)), -IMPOSSIBLE)
        np.fill_diagonal(stay, self.policy.wait_score)
        accepted = {}
        for i, j in zip(*linear_sum_assignment(-np.hstack([table, stay]))):
            if j >= len(absent) or table[i, j] <= -IMPOSSIBLE/2:
                continue
            rivals = [self.policy.wait_score-self.policy.margin, *np.delete(table[i], j), *np.delete(table[:, j], i)]
            if table[i, j]-max(rivals) >= self.policy.margin:
                accepted[waiting[i]] = absent[j]
        return accepted
