"""Per-visit event journal connecting identity, custody and geometry.

A Visit is the unit of analysis: one person's complete trajectory through
the store, from first appearance to exit (or timeout).  The journal
aggregates observations across cameras, linking custody events to the
person's global identity and floor coordinates when calibrated geometry
is available.

This bridges:
  - identity.SharedIdentity → who the person is across cameras
  - custody.CustodyTracker → what items they interact with
  - camera_geometry.CameraRig → where they are on the floor plan

Events are append-only within a visit. The journal never edits past
entries; identity revisions create new linked entries rather than
rewriting history. This preserves the audit trail needed for
staff-review evidence.
"""
from dataclasses import dataclass, field
from enum import Enum
import math


class VisitStatus(Enum):
    ACTIVE = "active"
    EXITED = "exited"
    TIMED_OUT = "timed_out"


class EventKind(Enum):
    ENTER = "enter"
    MOVE = "move"
    PICKUP = "pickup"
    PUTBACK = "putback"
    CHECKOUT_ZONE = "checkout_zone"
    EXIT = "exit"
    CAMERA_HANDOFF = "camera_handoff"
    IDENTITY_REVISION = "identity_revision"
    CUSTODY_CHANGE = "custody_change"


@dataclass(frozen=True)
class VisitEvent:
    kind: EventKind
    timestamp_s: float
    camera_id: str
    global_id: int | None = None
    floor_xy_m: tuple[float, float] | None = None
    item_id: str | None = None
    details: dict = field(default_factory=dict)

    def __post_init__(self):
        if not math.isfinite(self.timestamp_s):
            raise ValueError("Event requires finite timestamp")


@dataclass
class Visit:
    global_id: int
    status: VisitStatus = VisitStatus.ACTIVE
    first_seen_s: float = math.inf
    last_seen_s: float = -math.inf
    cameras_seen: set = field(default_factory=set)
    events: list = field(default_factory=list)
    items_carried: set = field(default_factory=set)
    items_returned: set = field(default_factory=set)
    items_settled: set = field(default_factory=set)
    items_unresolved: set = field(default_factory=set)

    def append(self, event: VisitEvent):
        self.events.append(event)
        self.first_seen_s = min(self.first_seen_s, event.timestamp_s)
        self.last_seen_s = max(self.last_seen_s, event.timestamp_s)
        self.cameras_seen.add(event.camera_id)
        if event.item_id:
            if event.kind == EventKind.PICKUP:
                self.items_carried.add(event.item_id)
                self.items_returned.discard(event.item_id)
            elif event.kind == EventKind.PUTBACK:
                self.items_returned.add(event.item_id)
                self.items_carried.discard(event.item_id)
            elif event.kind == EventKind.CUSTODY_CHANGE:
                state = event.details.get("state")
                if state == "settled":
                    self.items_settled.add(event.item_id)
                    self.items_carried.discard(event.item_id)
                elif state == "unresolved":
                    self.items_unresolved.add(event.item_id)

    @property
    def duration_s(self):
        if self.first_seen_s == math.inf:
            return 0.0
        return self.last_seen_s - self.first_seen_s

    @property
    def needs_review(self):
        """An exit with unresolved items triggers staff review."""
        return (self.status in (VisitStatus.EXITED, VisitStatus.TIMED_OUT)
                and len(self.items_unresolved) > 0)

    def summary(self):
        return dict(
            global_id=self.global_id,
            status=self.status.value,
            duration_s=round(self.duration_s, 2),
            cameras=sorted(self.cameras_seen),
            events_count=len(self.events),
            items_carried=sorted(self.items_carried),
            items_returned=sorted(self.items_returned),
            items_settled=sorted(self.items_settled),
            items_unresolved=sorted(self.items_unresolved),
            needs_review=self.needs_review
        )


class VisitJournal:
    """Manage all active and recently completed visits."""

    def __init__(self, timeout_s=600.0, max_completed=500):
        if timeout_s <= 0 or max_completed < 1:
            raise ValueError("Positive timeout and capacity required")
        self.timeout_s = timeout_s
        self.max_completed = max_completed
        self.active: dict[int, Visit] = {}
        self.completed: list[Visit] = []
        self.now = -math.inf

    def _ensure_visit(self, global_id):
        if global_id not in self.active:
            self.active[global_id] = Visit(global_id=global_id)
        return self.active[global_id]

    def record(self, event: VisitEvent):
        """Append an event to the appropriate visit."""
        if event.global_id is None:
            return None
        visit = self._ensure_visit(event.global_id)
        visit.append(event)
        self.now = max(self.now, event.timestamp_s)
        return visit

    def record_enter(self, global_id, timestamp_s, camera_id, floor_xy_m=None):
        return self.record(VisitEvent(
            EventKind.ENTER, timestamp_s, camera_id,
            global_id=global_id, floor_xy_m=floor_xy_m))

    def record_exit(self, global_id, timestamp_s, camera_id, floor_xy_m=None):
        event = VisitEvent(EventKind.EXIT, timestamp_s, camera_id,
                           global_id=global_id, floor_xy_m=floor_xy_m)
        visit = self._ensure_visit(global_id)
        visit.append(event)
        visit.status = VisitStatus.EXITED
        self._complete(global_id)
        return visit

    def record_pickup(self, global_id, item_id, timestamp_s, camera_id):
        return self.record(VisitEvent(
            EventKind.PICKUP, timestamp_s, camera_id,
            global_id=global_id, item_id=item_id))

    def record_putback(self, global_id, item_id, timestamp_s, camera_id):
        return self.record(VisitEvent(
            EventKind.PUTBACK, timestamp_s, camera_id,
            global_id=global_id, item_id=item_id))

    def record_handoff(self, global_id, timestamp_s, from_camera, to_camera):
        return self.record(VisitEvent(
            EventKind.CAMERA_HANDOFF, timestamp_s, to_camera,
            global_id=global_id,
            details={"from_camera": from_camera}))

    def record_move(self, global_id, timestamp_s, camera_id, floor_xy_m):
        return self.record(VisitEvent(
            EventKind.MOVE, timestamp_s, camera_id,
            global_id=global_id, floor_xy_m=floor_xy_m))

    def record_identity_revision(self, old_global_id, new_global_id, timestamp_s, camera_id, reason="appearance_link"):
        """Merge provisional visit history into target global_id via append-only audit entry."""
        if old_global_id == new_global_id:
            return self.active.get(new_global_id)
        target = self._ensure_visit(new_global_id)
        old = self.active.pop(old_global_id, None)
        if old is not None:
            for item_id in old.items_carried:
                target.items_carried.add(item_id)
                target.items_returned.discard(item_id)
            target.items_returned.update(old.items_returned)
            target.items_settled.update(old.items_settled)
            target.items_unresolved.update(old.items_unresolved)
            target.cameras_seen.update(old.cameras_seen)
            target.first_seen_s = min(target.first_seen_s, old.first_seen_s)
        revision = VisitEvent(
            EventKind.IDENTITY_REVISION, timestamp_s, camera_id,
            global_id=new_global_id,
            details={"old_global_id": old_global_id, "reason": reason,
                     "merged_events": len(old.events) if old else 0})
        target.append(revision)
        self.now = max(self.now, timestamp_s)
        return target

    def _complete(self, global_id):
        visit = self.active.pop(global_id, None)
        if visit:
            self.completed.append(visit)
            if len(self.completed) > self.max_completed:
                self.completed = self.completed[-self.max_completed:]

    def tick(self, timestamp_s):
        """Expire stale visits."""
        self.now = timestamp_s
        expired = []
        for gid, visit in list(self.active.items()):
            if timestamp_s - visit.last_seen_s > self.timeout_s:
                visit.status = VisitStatus.TIMED_OUT
                self._complete(gid)
                expired.append(visit)
        return expired

    def get_visits_needing_review(self):
        """Return completed visits with unresolved items."""
        return [v for v in self.completed if v.needs_review]

    def snapshot(self):
        return dict(
            active_visits=len(self.active),
            completed_visits=len(self.completed),
            review_needed=len(self.get_visits_needing_review()),
            active=[v.summary() for v in self.active.values()],
        )
