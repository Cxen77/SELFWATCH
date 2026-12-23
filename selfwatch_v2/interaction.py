"""Take, hand-over and put-back evidence from hands and item boxes over time.

A hand near an item on one frame proves nothing. A take needs two cues: one
person's hand stays at the item, and the item leaves its resting place. When two
people qualify, or the resting place was never seen, no event is produced.
"""
from dataclasses import dataclass, field
import math


@dataclass(frozen=True)
class InteractionPolicy:
    hold_s: float = .3          # contact must last this long
    gap_s: float = .3           # shorter detection gaps do not break contact
    reach_forearms: float = .6  # reach beyond the hand point, in forearm lengths
    moved: float = .5           # displacement, in item sizes, that counts as moved
    still: float = .2           # drift, in item sizes, that still counts as resting
    min_keypoint: float = .3
    max_candidates: int = 3     # more possible takers than this gives no event

    def __post_init__(self):
        if min(self.hold_s, self.gap_s, self.reach_forearms, self.moved, self.still) <= 0 or self.still >= self.moved:
            raise ValueError("Invalid interaction policy")


def hands(instance, policy=InteractionPolicy()):
    """(x, y, reach) per visible hand. Elbow and wrist are both required, so scale is measured."""
    points = getattr(instance, "keypoints_xyc", None)
    found = []
    if points is None or len(points) < 11:
        return found
    for elbow, wrist in ((7, 9), (8, 10)):
        (ex, ey, ec), (wx, wy, wc) = points[elbow], points[wrist]
        length = math.hypot(wx-ex, wy-ey)
        if min(ec, wc) < policy.min_keypoint or not math.isfinite(length) or length < 1:
            continue
        # The palm sits roughly a third of a forearm beyond the wrist.
        found.append((wx+(wx-ex)/3, wy+(wy-ey)/3, policy.reach_forearms*length))
    return found


def _gap(x, y, box):
    return math.hypot(max(box[0]-x, 0, x-box[2]), max(box[1]-y, 0, y-box[3]))


@dataclass
class _View:
    """One item as seen by one camera."""
    home: tuple | None = None                     # x, y, size at rest
    contacts: dict = field(default_factory=dict)  # person -> (first, last)
    rest: tuple | None = None                     # x, y, since


class InteractionDetector:
    def __init__(self, policy=InteractionPolicy()):
        self.policy, self.views, self.holder = policy, {}, {}

    def rename(self, old, new):
        """Follow an identity correction."""
        swap = lambda who: new if who == old else who
        self.holder = {item: tuple(sorted({swap(w) for w in person})) if isinstance(person, tuple) else swap(person)
                       for item, person in self.holder.items()}
        for view in self.views.values():
            if old in view.contacts:
                span = view.contacts.pop(old)
                other = view.contacts.get(new, span)
                view.contacts[new] = min(span[0], other[0]), max(span[1], other[1])

    def forget(self, item):
        self.holder.pop(item, None)
        self.views = {key: view for key, view in self.views.items() if key[1] != item}

    def update(self, camera, now, people, items):
        """people: {person ID: instance}; items: [{item_id, box_xyxy}]. Returns new events."""
        p, events = self.policy, []
        reach = {person: hands(instance, p) for person, instance in people.items()}
        for item in items:
            name, box = item["item_id"], item["box_xyxy"]
            view = self.views.setdefault((camera, name), _View())
            x, y, size = (box[0]+box[2])/2, (box[1]+box[3])/2, max(box[2]-box[0], box[3]-box[1])
            near = [person for person, points in reach.items() if any(_gap(hx, hy, box) <= r for hx, hy, r in points)]
            for person in near:
                first, last = view.contacts.get(person, (now, now))
                view.contacts[person] = (first if now-last <= p.gap_s else now), now
            view.contacts = {k: v for k, v in view.contacts.items() if now-v[1] <= p.gap_s}
            if view.rest is None or math.hypot(x-view.rest[0], y-view.rest[1]) > p.still*size:
                view.rest = x, y, now
            resting = not view.contacts and now-view.rest[2] >= p.hold_s
            holder = self.holder.get(name)
            if resting:
                if holder is not None:
                    at_home = view.home is not None and math.hypot(x-view.home[0], y-view.home[1]) <= p.moved*view.home[2]
                    unsure = isinstance(holder, tuple)
                    events.append(dict(kind="return", person=None if unsure else holder, candidates=holder if unsure else (), item_id=name, at_s=now, camera_id=camera,
                                       since_s=view.rest[2], at_home=at_home))
                    del self.holder[name]
                view.home = x, y, size
                continue
            moved = view.home is not None and math.hypot(x-view.home[0], y-view.home[1]) > p.moved*view.home[2]
            if holder is None and not moved:
                continue
            held = sorted(person for person, (first, last) in view.contacts.items() if last-first >= p.hold_s)
            since = min((view.contacts[person][0] for person in held), default=now)
            base = dict(item_id=name, at_s=now, camera_id=camera, since_s=since)
            unsure = isinstance(holder, tuple)
            if len(view.contacts) == 1 and len(held) == 1 and held[0] != holder:
                # One clear holder. This also settles an earlier unclear take.
                events.append(dict(base, kind="take" if holder is None or unsure else "transfer", person=held[0],
                                   previous=None if unsure else holder, candidates=()))
                self.holder[name] = held[0]
            elif holder is None and len(held) == len(view.contacts) and 2 <= len(held) <= p.max_candidates:
                # Several hands on it: record that one of them has it, without choosing.
                events.append(dict(base, kind="take", person=None, previous=None, candidates=tuple(held)))
                self.holder[name] = tuple(held)
        return events
