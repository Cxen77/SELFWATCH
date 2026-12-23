"""Follow everyday objects the general detector already knows, so custody can run on video.

This is a stand-in for a product detector. It knows a bottle from a bag, not one
product from another, and an object hidden in a hand comes back with a new name.
"""
import math

CARRIED = frozenset(("bottle", "cup", "wine glass", "bowl", "handbag", "backpack", "suitcase", "book", "cell phone",
                     "umbrella", "banana", "apple", "orange", "sandwich", "teddy bear", "laptop", "vase", "scissors",
                     "sports ball", "remote", "mouse", "keyboard", "toothbrush", "hair drier", "tie"))


class ItemTracks:
    """Callable for pipeline.process(item_source=...): observation -> [{item_id, box_xyxy, label}]."""

    def __init__(self, labels=CARRIED, min_score=.3, lost_s=2., reach=1.5):
        if not 0 < min_score <= 1 or lost_s <= 0 or reach <= 0:
            raise ValueError("Invalid item tracking settings")
        self.labels, self.min_score, self.lost_s, self.reach = frozenset(labels), min_score, lost_s, reach
        self.views, self.count = {}, 0

    def __call__(self, observation):
        frame = observation.frame
        now, scope = frame.captured_at_s, (frame.camera_id, frame.stream_epoch)
        known = [t for t in self.views.get(scope, []) if now-t["seen"] <= self.lost_s]
        boxes = [p for p in observation.instances if p.label in self.labels and p.score >= self.min_score]
        pairs = []
        for i, track in enumerate(known):
            for j, item in enumerate(boxes):
                if item.label != track["label"]:
                    continue
                a, b = track["box_xyxy"], item.box_xyxy
                size = max(a[2]-a[0], a[3]-a[1], b[2]-b[0], b[3]-b[1], 1.)
                distance = math.hypot((a[0]+a[2]-b[0]-b[2])/2, (a[1]+a[3]-b[1]-b[3])/2)/size
                if distance <= self.reach:
                    pairs.append((distance, i, j))
        used, taken, output = set(), set(), []
        for _, i, j in sorted(pairs):  # nearest pairs first
            if i in used or j in taken:
                continue
            used.add(i)
            taken.add(j)
            known[i].update(box_xyxy=tuple(boxes[j].box_xyxy), seen=now)
        for j, item in enumerate(boxes):
            if j not in taken:
                self.count += 1
                known.append(dict(item_id=f"{frame.camera_id}/{item.label} {self.count}", label=item.label,
                                  box_xyxy=tuple(item.box_xyxy), seen=now))
        self.views[scope] = known
        return [dict(item_id=t["item_id"], label=t["label"], box_xyxy=t["box_xyxy"]) for t in known if t["seen"] == now]
