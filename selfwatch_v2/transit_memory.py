"""Causal dormant-owner handoffs over configured camera transitions."""
from dataclasses import dataclass
import math
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class TransitPolicy:
    cosine: float = .74
    margin: float = .08
    confirmations: int = 2
    quiet_s: float = .45
    max_transit_s: float = 2.


class TransitMemory:
    """Associate new local owners with recently departed owners on allowed routes.

    Optional ``route_windows`` maps ``(src_camera, dst_camera) -> (min_s, max_s)``
    to enforce corridor-specific walking-time bounds while resolving multiple
    simultaneous candidates via global bipartite assignment with margin checks.
    """
    def __init__(self, routes, policy, route_windows=None):
        self.routes, self.policy = frozenset(routes), policy
        self.route_windows = {}
        if route_windows:
            for route, window in route_windows.items():
                lo, hi = float(window[0]), float(window[1])
                if lo < 0 or hi < lo or not (math.isfinite(lo) and math.isfinite(hi)):
                    raise ValueError(f"Invalid transit window for route {route}: {window}")
                self.route_windows[route] = (lo, hi)
        self.horizon_s = max(
            [self.policy.max_transit_s, *(hi for _, hi in self.route_windows.values())]
        )
        self.last = -math.inf
        self.records, self.pending, self.unresolved, self.local_ids = {}, {}, {}, {}
        self.next_id = 0

    def _window_for(self, src_camera, dst_camera):
        return self.route_windows.get(
            (src_camera, dst_camera),
            (self.policy.quiet_s, self.policy.max_transit_s),
        )

    def update(self, timestamp, sightings):
        if timestamp <= self.last or not math.isfinite(timestamp):
            raise ValueError("Expected increasing capture bundles")
        self.last = timestamp
        active = {obs.key: obs.feature for obs in sightings}
        if len(active) != len(sightings):
            raise ValueError("Duplicate local owner")
        self.records = {key: record for key, record in self.records.items()
                        if timestamp - record[1] <= self.horizon_s}
        self.local_ids = {key: value for key, value in self.local_ids.items() if key in self.records}
        # If a supposedly departed source reappears with its destination,
        # revoke the conflicting alias. Prefer the original owner if present.
        claims = {}
        for key in sorted(active.keys() & self.records.keys(),
                          key=lambda key: (self.records[key][0] != self.local_ids[key], self.local_ids[key])):
            gid, seen, feature = self.records[key]
            if gid in claims:
                self.records[key] = self.local_ids[key], seen, feature
            else:
                claims[gid] = key
        self.unresolved = {key: born for key, born in self.unresolved.items()
                           if key in self.records and timestamp - born <= self.horizon_s}
        occupied = {self.records[key][0] for key in active.keys() & self.records.keys()
                    if key not in self.pending}

        # Collect destination candidates and dormant source global IDs for joint assignment.
        dest_keys = sorted(
            key for key, feature in active.items()
            if feature is not None and not (key in self.records and key not in self.unresolved)
        )
        pair_scores = {}
        eligible_gids = set()
        for key in dest_keys:
            feature = active[key]
            scores = {}
            for source, (gid, seen, prototype) in self.records.items():
                if source in active or gid in occupied or prototype is None:
                    continue
                if (source[0], key[0]) not in self.routes:
                    continue
                min_s, max_s = self._window_for(source[0], key[0])
                dt = timestamp - seen
                if dt < min_s or dt > max_s:
                    continue
                similarity = float(prototype @ feature)
                scores[gid] = max(similarity, scores.get(gid, -1.))
                if similarity >= self.policy.cosine:
                    eligible_gids.add(gid)
            if scores:
                pair_scores[key] = scores

        proposals = {}
        if dest_keys and eligible_gids:
            gid_list = sorted(eligible_gids)
            invalid_cost = 1e6
            cost = np.full((len(dest_keys), len(gid_list)), invalid_cost, dtype=np.float64)
            for i, key in enumerate(dest_keys):
                scores = pair_scores.get(key, {})
                for j, gid in enumerate(gid_list):
                    sim = scores.get(gid, -1.)
                    if sim >= self.policy.cosine:
                        cost[i, j] = -sim
            row_ind, col_ind = linear_sum_assignment(cost)
            for i, j in zip(row_ind, col_ind):
                if cost[i, j] >= invalid_cost / 2:
                    continue
                key = dest_keys[i]
                gid = gid_list[j]
                sim = pair_scores[key][gid]
                row_rival = max(
                    (v for other_gid, v in pair_scores[key].items() if other_gid != gid),
                    default=-1.,
                )
                col_rival = max(
                    (pair_scores.get(other_key, {}).get(gid, -1.)
                     for other_key in dest_keys if other_key != key),
                    default=-1.,
                )
                if sim - row_rival >= self.policy.margin and sim - col_rival >= self.policy.margin:
                    proposals[key] = gid, sim

        output, next_pending = {}, {}
        ranked = sorted(active, key=lambda key: (-proposals.get(key, (0, -2.))[1], key))
        # Reserve every current local owner first. A new handoff cannot steal
        # an ID from a different current owner while evidence is ambiguous.
        for key in ranked:
            if key not in self.records:
                self.next_id += 1
                self.records[key] = self.next_id, timestamp, active[key]
                self.local_ids[key] = self.next_id
                self.unresolved[key] = timestamp
        current_ids = {self.records[key][0] for key in active}
        for key in ranked:
            gid, _, previous_feature = self.records[key]
            if key in proposals:
                target, _cosine = proposals[key]
                if target not in current_ids:
                    earlier = self.pending.get(key)
                    count = earlier[1] + 1 if earlier and earlier[0] == target else 1
                    if count >= self.policy.confirmations:
                        current_ids.add(target)
                        gid = target
                        self.unresolved.pop(key, None)
                    else:
                        next_pending[key] = target, count
            new_feat = active[key]
            if new_feat is None:
                feat = previous_feature
            elif previous_feature is None:
                feat = new_feat
            elif float(previous_feature @ new_feat) >= 0.5:
                merged = 0.75 * previous_feature + 0.25 * new_feat
                n = float(np.linalg.norm(merged))
                feat = merged / n if n > 1e-8 else previous_feature
            else:
                feat = previous_feature
            self.records[key] = gid, timestamp, feat
            output[key] = gid
        self.pending = next_pending
        return output
