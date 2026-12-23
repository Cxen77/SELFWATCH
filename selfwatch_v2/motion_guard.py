"""Motion-first camera-local tracker behind the same guard contract as v2 uses.

Two-stage association in the style of ByteTrack: confident detections first,
then weak detections may only CONTINUE a recently observed track, never start
one. Kalman prediction uses capture time, so 7 FPS and 30 FPS streams share one
set of parameters. Appearance is optional and never creates a match that motion
considers impossible, except for the explicit long-gap recovery step.

Local IDs are scoped to one camera and stream epoch. SharedIdentity remains the
only allocator of outward-facing Person IDs.
"""
from collections import deque
from itertools import combinations
from dataclasses import dataclass, replace
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from .tracking import missing_owner_regions


@dataclass(frozen=True)
class MotionPolicy:
    high_score: float = .5
    low_score: float = .1
    birth_score: float = .5
    match_cost: float = .8          # confident stage: 1 - IoU * score
    low_iou: float = .5
    tentative_cost: float = .7
    lost_s: float = 10.             # motion may re-attach a held track this long
    continue_s: float = .25         # weak evidence needs a sighting this recent
    appearance_weight: float = 0.   # re-ranks spatially valid pairs only
    recovery_s: float = 0.          # 0 disables appearance recovery
    recovery_cosine: float = .75
    recovery_margin: float = .06
    recovery_speed: float = 1.5     # person heights per second
    crossing_votes: int = 0         # 0 disables swap repair after two people cross
    crossing_iou: float = .3
    crossing_s: float = 3.
    crossing_margin: float = .1

    def __post_init__(self):
        if not 0 <= self.low_score <= self.high_score <= self.birth_score <= 1:
            raise ValueError("Scores must satisfy low <= high <= birth")
        if self.lost_s <= 0 or self.continue_s <= 0 or self.recovery_s < 0 or not 0 <= self.appearance_weight < 1:
            raise ValueError("Invalid motion tracking policy")


POLICIES = {
    "motion": MotionPolicy(),
    "motion_appearance": MotionPolicy(appearance_weight=.25),
    "motion_recovery": MotionPolicy(recovery_s=30.),
    "motion_full": MotionPolicy(appearance_weight=.25, recovery_s=30.),
    "motion_birth40": MotionPolicy(high_score=.4, birth_score=.4, appearance_weight=.25, recovery_s=30.),
    "motion_crossing": MotionPolicy(high_score=.4, birth_score=.4, appearance_weight=.25, recovery_s=30., crossing_votes=2),
    "motion_birth30": MotionPolicy(high_score=.3, birth_score=.3, appearance_weight=.25, recovery_s=30.),
}

# Selected on MOT17-02 at 30 and 10 FPS, then scored once on MOT17-09.
LIVE_POLICY = "motion_birth40"


def iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(high - low, 0, None).prod(2)
    area = lambda v: (v[:, 2]-v[:, 0]) * (v[:, 3]-v[:, 1])
    union = area(a)[:, None] + area(b)[None] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def assign(cost, limit):
    """Minimum-cost pairs under the limit. Invalid pairs never displace valid ones."""
    if not cost.size:
        return []
    rows, cols = linear_sum_assignment(np.where(cost <= limit, cost, 1e3))
    return [(r, c) for r, c in zip(rows, cols) if cost[r, c] <= limit]


class Kalman:
    """Constant-velocity centre/size filter; time is in 1/30 s units."""
    REFERENCE_HZ = 30.

    def __init__(self, box):
        z = self.measure(box)
        self.mean = np.r_[z, np.zeros(4)]
        size = np.array([z[2], z[3], z[2], z[3]])
        self.cov = np.diag(np.r_[.1*size, .0625*size]**2)

    @staticmethod
    def measure(box):
        x1, y1, x2, y2 = box
        return np.array([(x1+x2)/2, (y1+y2)/2, max(x2-x1, 1e-3), max(y2-y1, 1e-3)], float)

    def project(self, seconds, lost):
        """Predicted state without mutation."""
        dt = seconds*self.REFERENCE_HZ
        mean = self.mean.copy()
        if lost:
            mean[6:] = 0  # do not let an unseen person keep growing or shrinking
        size = np.maximum(np.array([mean[2], mean[3], mean[2], mean[3]]), 1e-3)
        move = np.eye(8)
        move[range(4), range(4, 8)] = dt
        position, velocity = (size/20)**2, (size/160)**2
        noise = np.zeros((8, 8))
        noise[range(4), range(4)] = position*dt + velocity*dt**3/3
        noise[range(4, 8), range(4, 8)] = velocity*dt
        noise[range(4), range(4, 8)] = noise[range(4, 8), range(4)] = velocity*dt**2/2
        mean = move @ mean
        mean[2:4] = np.maximum(mean[2:4], 1e-3)
        return mean, move @ self.cov @ move.T + noise

    def correct(self, prediction, box):
        mean, cov = prediction
        size = np.array([mean[2], mean[3], mean[2], mean[3]])
        gain = np.linalg.solve(cov[:4, :4] + np.diag((size/20)**2), cov[:4]).T
        self.mean = mean + gain @ (self.measure(box)-mean[:4])
        self.cov = cov - gain @ cov[:4]
        self.cov = (self.cov + self.cov.T)/2

    @staticmethod
    def box(mean):
        x, y, w, h = mean[:4]
        return np.array([x-w/2, y-h/2, x+w/2, y+h/2])


class MotionTrack:
    def __init__(self, local_id, box, now, confirmed):
        self.local_id, self.confirmed = local_id, confirmed
        self.filter = Kalman(box)
        self.last_box = tuple(box)
        self.first_seen = self.last_seen = now
        self.hits, self.embedding, self.method = 1, None, "birth"
        self.history = deque(maxlen=64)
        self.remember(box, now)

    def remember(self, box, now):
        self.history.append([now, (box[0]+box[2])/2, (box[1]+box[3])/2])

    def learn(self, vector):
        if vector is None:
            return
        vector = np.asarray(vector, float)
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm < 1e-8:
            raise ValueError("Track embeddings must be finite nonzero vectors")
        vector = vector/norm
        blended = vector if self.embedding is None else .9*self.embedding + .1*vector
        self.embedding = blended/max(np.linalg.norm(blended), 1e-8)


class MotionGuard:
    name = "motion_two_stage"

    def __init__(self, policy=LIVE_POLICY):
        self.policy_name = policy if isinstance(policy, str) else "custom"
        self.policy = POLICIES[policy] if isinstance(policy, str) else policy
        self.camera = self.epoch = self.previous_time = None
        self.memory, self.audit = [], {}
        self.tracks, self.next_id, self.watch = [], 1, {}

    def _reset(self, frame):
        self.camera, self.epoch, self.previous_time = frame.camera_id, frame.stream_epoch, None
        self.tracks, self.next_id, self.memory, self.watch = [], 1, [], {}

    def recovery_regions(self, frame):
        if (frame.camera_id, frame.stream_epoch) != (self.camera, self.epoch):
            return []
        return missing_owner_regions(self.memory, frame)

    def preview(self, frame, instances):
        """Predict and hint which track each crop belongs to, for ReID scheduling."""
        if self.camera is not None and frame.camera_id != self.camera:
            raise ValueError("A camera-local tracker cannot consume another camera")
        if self.epoch != frame.stream_epoch:
            self._reset(frame)
        if self.previous_time is not None and frame.captured_at_s <= self.previous_time:
            raise ValueError("Camera timestamps must strictly increase")
        now = frame.captured_at_s
        self.elapsed = now-self.previous_time if self.previous_time is not None else 0.
        self._people = [(i, p) for i, p in enumerate(instances)
                        if p.label.lower() == "person" and p.score >= self.policy.low_score
                        and p.box_xyxy[2]-p.box_xyxy[0] >= 1 and p.box_xyxy[3]-p.box_xyxy[1] >= 1]
        # Predict from the last measurement, so skipped frames do not accumulate.
        self._predicted = {t.local_id: t.filter.project(now-t.last_seen, self._is_lost(t)) for t in self.tracks}
        self._boxes = {key: Kalman.box(value[0]) for key, value in self._predicted.items()}
        overlap = iou_matrix([self._boxes[t.local_id] for t in self.tracks],
                             [p.box_xyxy for _, p in self._people])
        hints = {c: self.tracks[r] for r, c in assign(1-overlap, .9)}
        return [dict(instance_index=i, hits=hints[c].hits if c in hints else 1,
                     local_id=hints[c].local_id if c in hints else -(frame.frame_index*65536+i+1))
                for c, (i, _) in enumerate(self._people)]

    def _is_lost(self, track):
        return self.previous_time is not None and track.last_seen < self.previous_time

    def _update(self, track, index, person, now, vector, method):
        track.filter.correct(self._predicted[track.local_id], person.box_xyxy)
        track.last_box, track.last_seen = tuple(person.box_xyxy), now
        track.hits, track.method = track.hits+1, method
        track.remember(person.box_xyxy, now)
        if person.score >= self.policy.high_score:
            track.learn(vector)
        self._matched[index] = track

    def _spatial_cost(self, tracks, people):
        overlap = iou_matrix([self._boxes[t.local_id] for t in tracks], [p.box_xyxy for _, p in people])
        return 1 - overlap*np.array([p.score for _, p in people]).reshape(1, -1)

    def _recover(self, track, now):
        """Let a newly confirmed track resume one clearly best missing owner."""
        policy, scored = self.policy, []
        if not policy.recovery_s or track.embedding is None:
            return None
        x, y, _, height = Kalman.measure(track.last_box)
        for old in self.tracks:
            if (old is track or not old.confirmed or old.embedding is None or old.last_seen >= track.first_seen
                    or now-old.last_seen > policy.recovery_s):
                continue
            ox, oy, _, old_height = Kalman.measure(old.last_box)
            scale = max(height, old_height)
            if math.hypot(x-ox, y-oy) > scale*(1+policy.recovery_speed*(now-old.last_seen)):
                continue
            scored.append((float(old.embedding @ track.embedding), old))
        scored.sort(key=lambda row: (-row[0], row[1].local_id))
        if not scored or scored[0][0] < policy.recovery_cosine:
            return None
        if len(scored) > 1 and scored[0][0]-scored[1][0] < policy.recovery_margin:
            self._counts["ambiguous_recoveries"] += 1
            return None
        return scored[0][1]

    def commit(self, frame, instances, image, embeddings):
        policy, now = self.policy, frame.captured_at_s
        self._matched = {}
        self._counts = dict(confident=0, weak=0, tentative=0, births=0, recoveries=0, ambiguous_recoveries=0, crossing_swaps=0)
        first = self.previous_time is None
        high = [(i, p) for i, p in self._people if p.score >= policy.high_score]
        low = [(i, p) for i, p in self._people if p.score < policy.high_score]
        holding = [t for t in self.tracks if t.confirmed and now-t.last_seen <= policy.lost_s]
        tentative = [t for t in self.tracks if not t.confirmed]

        # 1. Confident detections against every held owner.
        spatial = self._spatial_cost(holding, high)
        cost = spatial.copy()
        if policy.appearance_weight:
            for r, track in enumerate(holding):
                for c, (i, _) in enumerate(high):
                    vector = embeddings.get(i)
                    if track.embedding is not None and vector is not None:
                        distance = 1-float(track.embedding @ vector)/max(float(np.linalg.norm(vector)), 1e-8)
                        cost[r, c] = (1-policy.appearance_weight)*spatial[r, c] + policy.appearance_weight*distance
        cost = np.where(spatial <= policy.match_cost, cost, 1e3)
        for r, c in assign(cost, 2.):
            self._update(holding[r], high[c][0], high[c][1], now, embeddings.get(high[c][0]), "motion_confident")
            self._counts["confident"] += 1

        # 2. Weak detections only continue owners seen at the previous step.
        recent = [t for t in holding if t.last_seen < now and
                  (not self._is_lost(t) or now-t.last_seen <= policy.continue_s)]
        overlap = iou_matrix([self._boxes[t.local_id] for t in recent], [p.box_xyxy for _, p in low])
        for r, c in assign(1-overlap, 1-policy.low_iou):
            self._update(recent[r], low[c][0], low[c][1], now, None, "motion_weak")
            self._counts["weak"] += 1

        # 3. A birth needs a second confident sighting before it is published.
        rest = [(i, p) for i, p in high if i not in self._matched]
        for r, c in assign(self._spatial_cost(tentative, rest), policy.tentative_cost):
            track = tentative[r]
            self._update(track, rest[c][0], rest[c][1], now, embeddings.get(rest[c][0]), "motion_confirmed")
            track.confirmed = True
            self._counts["tentative"] += 1
            old = self._recover(track, now)
            if old is not None:
                self.tracks.remove(old)
                track.local_id, track.method = old.local_id, "appearance_recovery"
                track.hits += old.hits
                track.embedding = old.embedding
                self._counts["recoveries"] += 1
        self.tracks = [t for t in self.tracks if t.confirmed or t.last_seen == now]

        for i, person in high:
            if i in self._matched or person.score < policy.birth_score:
                continue
            track = MotionTrack(self.next_id, person.box_xyxy, now, confirmed=first)
            self.next_id += 1
            track.learn(embeddings.get(i))
            self.tracks.append(track)
            self._matched[i] = track
            self._counts["births"] += 1

        keep = max(policy.lost_s, policy.recovery_s)
        self.tracks = [t for t in self.tracks if now-t.last_seen <= keep]
        if policy.crossing_votes:
            self._crossings(now, embeddings)
        self.previous_time = now
        output = [dict(instance_index=i, camera_id=frame.camera_id, stream_epoch=frame.stream_epoch,
                       local_id=t.local_id, tracker_local_id=t.local_id, hits=t.hits,
                       trajectory=[list(p) for p in t.history], status="observed", protection_state="ACTIVE",
                       memory_update_allowed=t.method != "motion_weak",
                       cross_view_update_allowed=t.method != "motion_weak",
                       visual_suppressed=False, suppression_reason=None,
                       association_method=t.method, coordinate_space="image_pixels")
                  for i, t in self._matched.items() if t.confirmed]
        self.memory = [self._record(t, now) for t in sorted(self.tracks, key=lambda t: t.local_id) if t.confirmed]
        missing = sum(not r["observed"] for r in self.memory)
        # phantom/warm/frozen keys keep saved reviews readable; this tracker has no such states.
        self.audit = dict(captured_at_s=now, policy=self.policy_name, held_count=missing, phantom_count=missing,
                          warm_count=0, frozen_local_ids=[], suppressed_entries=[], association=dict(self._counts))
        self.continuity_audit = dict(self._counts)
        return sorted(output, key=lambda t: t["instance_index"])

    def _crossings(self, now, embeddings):
        """Repair an ID swap between two people who crossed.

        Their appearance is remembered when the boxes start to overlap. Once they
        are apart, each fresh embedding votes for its own or the other memory.
        Enough clear votes against both give one swap; anything less changes nothing.
        """
        policy = self.policy
        live = {t.local_id: t for t in self.tracks if t.confirmed}
        apart = lambda a, b: iou_matrix([a.last_box], [b.last_box])[0, 0] < policy.crossing_iou
        for a, b in combinations([t for t in live.values() if t.last_seen == now], 2):
            key = tuple(sorted((a.local_id, b.local_id)))
            if key not in self.watch and a.embedding is not None and b.embedding is not None and not apart(a, b):
                self.watch[key] = dict(until=now+policy.crossing_s, votes={k: [] for k in key},
                                       memory={a.local_id: a.embedding.copy(), b.local_id: b.embedding.copy()})
        fresh = {}
        for index, track in self._matched.items():
            vector = embeddings.get(index)
            if vector is not None:
                vector = np.asarray(vector, float)
                fresh[track.local_id] = vector/max(np.linalg.norm(vector), 1e-8)
        for key, watch in list(self.watch.items()):
            a, b = live.get(key[0]), live.get(key[1])
            if a is None or b is None or now > watch["until"]:
                del self.watch[key]
                continue
            if not apart(a, b):
                watch["until"] = now+policy.crossing_s
                continue
            for own, other in (key, key[::-1]):
                if own in fresh:
                    watch["votes"][own].append(float(fresh[own] @ watch["memory"][own])-float(fresh[own] @ watch["memory"][other]))
            votes = list(watch["votes"].values())
            if min(map(len, votes)) < policy.crossing_votes:
                continue
            del self.watch[key]
            if all(np.mean(v) <= -policy.crossing_margin for v in votes):
                a.local_id, b.local_id = b.local_id, a.local_id
                a.hits, b.hits = b.hits, a.hits
                a.embedding, b.embedding = watch["memory"][a.local_id], watch["memory"][b.local_id]
                a.method = b.method = "crossing_repair"
                self._counts["crossing_swaps"] += 1
                live = {t.local_id: t for t in self.tracks if t.confirmed}

    @staticmethod
    def _record(track, now):
        age = now-track.last_seen
        record = dict(local_id=track.local_id, observed=age == 0, last_seen_s=track.last_seen, age_s=age,
                      state="ACTIVE" if age == 0 else "HELD")
        if age:
            record.update(predicted_box_xyxy=[float(v) for v in Kalman.box(track.filter.project(age, True)[0])],
                          prediction_confidence=math.exp(-age/2))
        return record

    def close(self):
        pass


def policy_with(name, **changes):
    """A named policy with explicit overrides, for controlled experiments."""
    return replace(POLICIES[name], **changes)
