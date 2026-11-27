"""World-space visit, pose-guarded interaction, and custody engine.

Connects Stage 4 cross-camera identity (including identity revisions),
Stage 2 whole-body wrist/pose keypoints, Stage 5 bystander-guarded pickup
evidence, and Stage 6-7 uncertain custody + visit journal tracking into one
bounded world-space entity state machine.
"""
from dataclasses import dataclass
import math

from selfwatch_v2.custody import CustodyEvidence, CustodyState, CustodyTracker
from selfwatch_v2.visit_journal import EventKind, VisitEvent, VisitJournal


def _box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _actor_bystander_occluded(actor_box, all_boxes, iou_threshold):
    """Suppress interaction triggers when a foreground bystander overlaps."""
    actor_bottom = actor_box[3]
    for other in all_boxes:
        if other is actor_box or other == actor_box:
            continue
        if other[3] > actor_bottom and _box_iou(actor_box, other) >= iou_threshold:
            return True
    return False


def _hand_reach_points(instance):
    """Extract wrist keypoints when confident, else mid-upper body fallback."""
    kpts = getattr(instance, "keypoints_xyc", None)
    if kpts is not None and len(kpts) >= 11:
        wrists = []
        for idx in (9, 10):
            x, y, c = kpts[idx]
            if math.isfinite(x) and math.isfinite(y) and c >= 0.3:
                wrists.append((float(x), float(y)))
        if wrists:
            return wrists
    x1, y1, x2, y2 = instance.box_xyxy
    return [(0.5 * (x1 + x2), y1 + 0.45 * (y2 - y1))]


def _point_to_box_distance(px, py, box):
    x1, y1, x2, y2 = box
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    return math.hypot(dx, dy)


def _in_any_zone(xy, zones):
    if xy is None or not zones:
        return None
    x, y = xy
    items = zones.items() if isinstance(zones, dict) else enumerate(zones)
    for name, (x1, y1, x2, y2) in items:
        if x1 <= x <= x2 and y1 <= y <= y2:
            return name
    return None


@dataclass
class WorldEntity:
    """World-space state of an active tracked shopper across blind spots."""
    global_id: int
    last_camera_id: str
    last_seen_s: float
    floor_xy_m: tuple[float, float] | None = None
    last_confidence: float = 1.0


class VisitEngine:
    """Fuses multi-camera IDs, pose reach cues, floor zones, and POS settlements."""

    def __init__(
        self,
        journal=None,
        custody=None,
        blind_spot_half_life_s=5.0,
        move_threshold_m=0.25,
        bystander_iou=0.35,
        reach_radius_px=65.0,
        checkout_zones=None,
        exit_zones=None,
    ):
        if blind_spot_half_life_s <= 0 or reach_radius_px < 0:
            raise ValueError("Positive blind_spot_half_life_s and non-negative reach_radius_px required")
        self.journal = journal or VisitJournal()
        self.custody = custody or CustodyTracker()
        self.blind_spot_half_life_s = float(blind_spot_half_life_s)
        self.move_threshold_m = float(move_threshold_m)
        self.bystander_iou = float(bystander_iou)
        self.reach_radius_px = float(reach_radius_px)
        self.checkout_zones = checkout_zones or {}
        self.exit_zones = exit_zones or {}
        self.entities: dict[int, WorldEntity] = {}
        self.now = -math.inf

    def revise_identity(self, old_global_id, new_global_id, timestamp_s, camera_id, reason="appearance_link"):
        """Migrate world entity and active custody ownership on ID revision."""
        if old_global_id is None or new_global_id is None or old_global_id == new_global_id:
            return
        old_key, new_key = str(old_global_id), str(new_global_id)
        for record in self.custody.items.values():
            if record.person_id == old_key:
                record.person_id = new_key
        old_entity = self.entities.pop(old_global_id, None)
        if old_entity is not None and new_global_id not in self.entities:
            self.entities[new_global_id] = WorldEntity(
                global_id=new_global_id,
                last_camera_id=old_entity.last_camera_id,
                last_seen_s=old_entity.last_seen_s,
                floor_xy_m=old_entity.floor_xy_m,
                last_confidence=old_entity.last_confidence,
            )
        self.journal.record_identity_revision(
            old_global_id, new_global_id, timestamp_s, camera_id, reason=reason
        )

    def record_pos_settlement(self, item_id, timestamp_s, camera_id="pos"):
        """Attach asynchronous POS settlement to custody and the owning visit."""
        record = self.custody.confirm_settlement(
            item_id, CustodyEvidence(camera_id=camera_id, timestamp_s=timestamp_s, source="pos", confidence=1.0)
        )
        if record is None or record.person_id is None:
            return None
        try:
            gid = int(record.person_id)
        except ValueError:
            return record
        event = VisitEvent(
            EventKind.CUSTODY_CHANGE,
            timestamp_s,
            camera_id,
            global_id=gid,
            item_id=item_id,
            details={"state": "settled"},
        )
        if gid in self.journal.active:
            self.journal.record(event)
        else:
            for visit in reversed(self.journal.completed):
                if visit.global_id == gid:
                    visit.append(event)
                    visit.items_unresolved.discard(item_id)
                    break
        return record

    def step(self, observation, tracks, floor_positions=None, item_tracks=None, identity_events=None):
        """Process one capture-ordered observation frame and return world snapshot."""
        frame = observation.frame
        now = float(frame.captured_at_s)
        cam = frame.camera_id
        self.now = max(self.now, now)

        if identity_events:
            for ev in identity_events:
                self.revise_identity(
                    ev.get("old_global_id"),
                    ev.get("global_id"),
                    float(ev.get("captured_at_s", now)),
                    str(ev.get("camera_id", cam)),
                    reason=str(ev.get("method", "identity_link")),
                )

        # Build active actor list and detect any inline track revisions.
        active_actors = []
        all_person_boxes = []
        for track in tracks:
            gid = track.get("global_id")
            old_gid = track.get("old_global_id")
            if old_gid is not None and gid is not None and old_gid != gid:
                self.revise_identity(old_gid, gid, now, cam)
            idx = track.get("instance_index")
            if idx is None or not (0 <= idx < len(observation.instances)):
                continue
            inst = observation.instances[idx]
            all_person_boxes.append(inst.box_xyxy)
            if gid is not None:
                active_actors.append((gid, track, inst))

        seen_gids = set()
        exited_gids = set()
        for gid, track, inst in active_actors:
            seen_gids.add(gid)
            floor_xy = None
            if floor_positions and track.get("local_id") in floor_positions:
                floor_xy = floor_positions[track["local_id"]]
            elif "floor_xy_m" in track:
                floor_xy = track["floor_xy_m"]

            entity = self.entities.get(gid)
            if entity is None:
                self.journal.record_enter(gid, now, cam, floor_xy_m=floor_xy)
                entity = WorldEntity(global_id=gid, last_camera_id=cam, last_seen_s=now, floor_xy_m=floor_xy)
                self.entities[gid] = entity
            else:
                if entity.last_camera_id != cam:
                    self.journal.record_handoff(gid, now, entity.last_camera_id, cam)
                if floor_xy is not None:
                    if entity.floor_xy_m is None or math.hypot(
                        floor_xy[0] - entity.floor_xy_m[0],
                        floor_xy[1] - entity.floor_xy_m[1],
                    ) >= self.move_threshold_m:
                        self.journal.record_move(gid, now, cam, floor_xy)
                    entity.floor_xy_m = floor_xy
                entity.last_camera_id = cam
                entity.last_seen_s = now
                entity.last_confidence = 1.0

            if _in_any_zone(entity.floor_xy_m, self.checkout_zones) is not None:
                for record in self.custody.items.values():
                    if record.person_id == str(gid) and record.state in (CustodyState.OBSERVED, CustodyState.INFERRED):
                        ev = CustodyEvidence(cam, now, "geometry", confidence=1.0)
                        if self.custody.observe_checkout(record.item_id, ev) is not None:
                            self.journal.record(VisitEvent(
                                EventKind.CHECKOUT_ZONE, now, cam,
                                global_id=gid, floor_xy_m=entity.floor_xy_m, item_id=record.item_id))

            if _in_any_zone(entity.floor_xy_m, self.exit_zones) is not None:
                ev = CustodyEvidence(cam, now, "geometry", confidence=1.0)
                for record in self.custody.person_exited(str(gid), ev):
                    self.journal.record(VisitEvent(
                        EventKind.CUSTODY_CHANGE, now, cam,
                        global_id=gid, floor_xy_m=entity.floor_xy_m,
                        item_id=record.item_id, details={"state": "unresolved"}))
                self.journal.record_exit(gid, now, cam, floor_xy_m=entity.floor_xy_m)
                self.entities.pop(gid, None)
                exited_gids.add(gid)

        # Stage 5 pose-reach pickup detection with bystander occlusion suppression.
        visible_items = set()
        if item_tracks:
            unoccluded_reaches = [
                (gid, _hand_reach_points(inst), inst.keypoints_xyc is not None)
                for gid, _track, inst in active_actors
                if gid not in exited_gids
                and not _actor_bystander_occluded(inst.box_xyxy, all_person_boxes, self.bystander_iou)
            ]
            for item in item_tracks:
                item_id = item["item_id"]
                item_box = item["box_xyxy"]
                visible_items.add(item_id)
                best = None
                for gid, points, has_pose in unoccluded_reaches:
                    dist = min(_point_to_box_distance(px, py, item_box) for px, py in points)
                    if dist <= self.reach_radius_px and (best is None or dist < best[0]):
                        best = (dist, gid, has_pose)
                if best is not None:
                    _dist, gid, has_pose = best
                    ev = CustodyEvidence(cam, now, "pose" if has_pose else "detector", confidence=0.9 if has_pose else 0.7)
                    self.custody.observe_pickup(item_id, str(gid), ev)
                    self.journal.record_pickup(gid, item_id, now, cam)

            # Decay items previously observed in this camera if now occluded.
            for record in self.custody.items.values():
                if record.item_id not in visible_items and record.state == CustodyState.OBSERVED:
                    try:
                        owner_gid = int(record.person_id) if record.person_id is not None else None
                    except ValueError:
                        owner_gid = None
                    if owner_gid in seen_gids:
                        self.custody.observe_occlusion(
                            record.item_id, CustodyEvidence(cam, now, "detector", confidence=0.6)
                        )

        # Decay world confidence across camera blind spots and expire stale visits.
        for entity in self.entities.values():
            if entity.global_id not in seen_gids:
                dt = max(0.0, now - entity.last_seen_s)
                entity.last_confidence = math.exp(-dt / self.blind_spot_half_life_s)
        self.custody.tick(now)
        self.journal.tick(now)
        return self.snapshot()

    def snapshot(self):
        return dict(
            timestamp_s=self.now,
            active_entities=[
                dict(
                    global_id=e.global_id,
                    camera_id=e.last_camera_id,
                    floor_xy_m=e.floor_xy_m,
                    confidence=round(e.last_confidence, 4),
                    age_s=round(max(0.0, self.now - e.last_seen_s), 3),
                )
                for e in sorted(self.entities.values(), key=lambda x: x.global_id)
            ],
            journal=self.journal.snapshot(),
            custody=self.custody.summary(),
            review_queue=[v.summary() for v in self.journal.get_visits_needing_review()],
        )
