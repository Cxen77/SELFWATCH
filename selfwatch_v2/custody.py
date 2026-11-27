"""Uncertain item-custody state machine for person–item interactions.

Tracks observed and inferred associations between persons and merchandise
items across occlusions and camera transitions.  Every state transition
records provenance (which camera, timestamp, observation type) so that
downstream alert logic can distinguish measured from inferred custody.

States model what is KNOWN, not what is suspected:
  SHELF       — item is on its designated shelf or fixture
  OBSERVED    — item was seen in a person's reach zone / hands
  INFERRED    — item was last observed with a person, now occluded
  RETURNED    — item returned to a shelf zone
  CHECKOUT    — item presented at a checkout zone
  SETTLED     — POS transaction confirmed
  UNRESOLVED  — person exited without settlement
  UNKNOWN     — insufficient evidence to classify

No state implies theft. UNRESOLVED means the system cannot confirm
payment from available evidence; it is a review trigger, not an accusation.
"""
from dataclasses import dataclass, field
from enum import Enum
import math


class CustodyState(Enum):
    SHELF = "shelf"
    OBSERVED = "observed"
    INFERRED = "inferred"
    RETURNED = "returned"
    CHECKOUT = "checkout"
    SETTLED = "settled"
    UNRESOLVED = "unresolved"
    UNKNOWN = "unknown"


# Valid state transitions and what evidence they require.
_TRANSITIONS = {
    CustodyState.SHELF:      {CustodyState.OBSERVED, CustodyState.UNKNOWN},
    CustodyState.OBSERVED:   {CustodyState.INFERRED, CustodyState.RETURNED,
                              CustodyState.CHECKOUT, CustodyState.OBSERVED},
    CustodyState.INFERRED:   {CustodyState.OBSERVED, CustodyState.RETURNED,
                              CustodyState.CHECKOUT, CustodyState.UNRESOLVED,
                              CustodyState.UNKNOWN},
    CustodyState.RETURNED:   {CustodyState.OBSERVED, CustodyState.SHELF},
    CustodyState.CHECKOUT:   {CustodyState.SETTLED, CustodyState.OBSERVED,
                              CustodyState.UNRESOLVED},
    CustodyState.SETTLED:    set(),  # Terminal for this visit.
    CustodyState.UNRESOLVED: {CustodyState.SETTLED},  # POS reconciliation can resolve.
    CustodyState.UNKNOWN:    {CustodyState.OBSERVED, CustodyState.SHELF,
                              CustodyState.INFERRED},
}


@dataclass(frozen=True)
class CustodyEvidence:
    camera_id: str
    timestamp_s: float
    source: str  # "detector", "pose", "geometry", "pos", "timeout"
    confidence: float = 1.0

    def __post_init__(self):
        if not math.isfinite(self.timestamp_s) or not 0 < self.confidence <= 1:
            raise ValueError("Evidence requires finite timestamp and valid confidence")


@dataclass
class CustodyRecord:
    item_id: str
    person_id: str | None
    state: CustodyState
    history: list = field(default_factory=list)
    last_updated_s: float = 0.0

    def __post_init__(self):
        if not self.item_id:
            raise ValueError("Item ID required")


class CustodyTracker:
    """Track uncertain custody for all observed items within one visit context.

    Designed to be fed observations from one or more cameras. Never makes
    theft claims. Exit without settlement produces UNRESOLVED, which is
    an auditable staff-review trigger.
    """
    def __init__(self, occlusion_timeout_s=5.0, checkout_timeout_s=30.0):
        if occlusion_timeout_s <= 0 or checkout_timeout_s <= 0:
            raise ValueError("Positive timeouts required")
        self.occlusion_timeout_s = occlusion_timeout_s
        self.checkout_timeout_s = checkout_timeout_s
        self.items: dict[str, CustodyRecord] = {}
        self.now = -math.inf

    def _transition(self, record, new_state, evidence):
        if new_state not in _TRANSITIONS[record.state]:
            raise ValueError(
                f"Invalid custody transition: {record.state.value} → {new_state.value} "
                f"for item {record.item_id}"
            )
        record.history.append(dict(
            from_state=record.state.value, to_state=new_state.value,
            person_id=record.person_id, evidence=dict(
                camera_id=evidence.camera_id, timestamp_s=evidence.timestamp_s,
                source=evidence.source, confidence=evidence.confidence
            )))
        record.state = new_state
        record.last_updated_s = evidence.timestamp_s

    def register_shelf_item(self, item_id, evidence):
        """An item is observed on a shelf. Idempotent if already SHELF."""
        if item_id in self.items and self.items[item_id].state == CustodyState.SHELF:
            return self.items[item_id]
        record = CustodyRecord(item_id=item_id, person_id=None,
                               state=CustodyState.SHELF,
                               last_updated_s=evidence.timestamp_s)
        record.history.append(dict(from_state=None, to_state="shelf",
                                   person_id=None, evidence=dict(
                                       camera_id=evidence.camera_id,
                                       timestamp_s=evidence.timestamp_s,
                                       source=evidence.source,
                                       confidence=evidence.confidence)))
        self.items[item_id] = record
        return record

    def observe_pickup(self, item_id, person_id, evidence):
        """A person is observed taking/holding an item."""
        if item_id not in self.items:
            # First time seeing this item, create with UNKNOWN then transition.
            record = CustodyRecord(item_id=item_id, person_id=None,
                                   state=CustodyState.UNKNOWN,
                                   last_updated_s=evidence.timestamp_s)
            record.history.append(dict(from_state=None, to_state="unknown",
                                       person_id=None, evidence=dict(
                                           camera_id=evidence.camera_id,
                                           timestamp_s=evidence.timestamp_s,
                                           source="initial", confidence=1.0)))
            self.items[item_id] = record
        record = self.items[item_id]
        record.person_id = person_id
        self._transition(record, CustodyState.OBSERVED, evidence)
        return record

    def observe_occlusion(self, item_id, evidence):
        """Item last seen with a person but now not visible."""
        record = self.items.get(item_id)
        if record is None or record.state != CustodyState.OBSERVED:
            return None
        self._transition(record, CustodyState.INFERRED, evidence)
        return record

    def observe_return(self, item_id, evidence):
        """Item returned to a shelf zone."""
        record = self.items.get(item_id)
        if record is None:
            return None
        if record.state in (CustodyState.OBSERVED, CustodyState.INFERRED):
            target = CustodyState.RETURNED
        else:
            return None
        self._transition(record, target, evidence)
        record.person_id = None
        return record

    def observe_checkout(self, item_id, evidence):
        """Item presented at a checkout zone."""
        record = self.items.get(item_id)
        if record is None or record.state not in (CustodyState.OBSERVED, CustodyState.INFERRED):
            return None
        self._transition(record, CustodyState.CHECKOUT, evidence)
        return record

    def confirm_settlement(self, item_id, evidence):
        """POS transaction confirms purchase."""
        record = self.items.get(item_id)
        if record is None or record.state not in (CustodyState.CHECKOUT, CustodyState.UNRESOLVED):
            return None
        self._transition(record, CustodyState.SETTLED, evidence)
        return record

    def person_exited(self, person_id, evidence):
        """A person left the store without confirmed settlement for their items."""
        unresolved = []
        for record in self.items.values():
            if record.person_id != person_id:
                continue
            if record.state in (CustodyState.OBSERVED, CustodyState.INFERRED):
                self._transition(record, CustodyState.UNRESOLVED
                                 if record.state == CustodyState.INFERRED
                                 else CustodyState.INFERRED, evidence)
                if record.state == CustodyState.INFERRED:
                    self._transition(record, CustodyState.UNRESOLVED, evidence)
                unresolved.append(record)
            elif record.state == CustodyState.CHECKOUT:
                self._transition(record, CustodyState.UNRESOLVED, evidence)
                unresolved.append(record)
        return unresolved

    def tick(self, timestamp_s):
        """Advance clock; timeout stale inferred items to UNKNOWN."""
        self.now = timestamp_s
        timed_out = []
        for record in self.items.values():
            if (record.state == CustodyState.INFERRED
                    and timestamp_s - record.last_updated_s > self.occlusion_timeout_s):
                timeout_evidence = CustodyEvidence(
                    camera_id="system", timestamp_s=timestamp_s,
                    source="timeout", confidence=0.5)
                self._transition(record, CustodyState.UNKNOWN, timeout_evidence)
                timed_out.append(record)
        return timed_out

    def summary(self):
        """Return a snapshot of all tracked items and their custody state."""
        return [dict(item_id=r.item_id, person_id=r.person_id,
                     state=r.state.value, transitions=len(r.history),
                     last_updated_s=r.last_updated_s)
                for r in self.items.values()]
