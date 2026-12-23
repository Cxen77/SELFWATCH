"""Custody that can be corrected when an identity was wrong.

Events are stored against the camera track that was actually observed, never
against a person ID. Who a track belongs to is a separate, revisable statement.
Changing it recomputes only the items those tracks touched; the evidence itself
is never edited.
"""
from dataclasses import dataclass
import math

KINDS = ("take", "transfer", "return", "checkout", "exit")


@dataclass(frozen=True)
class LedgerEvent:
    event_id: str
    kind: str
    at_s: float
    track: tuple              # camera, stream epoch, local ID
    item_id: str | None = None  # None only for exit
    register: str | None = None
    alternates: tuple = ()      # other tracks that may equally have done it

    def __post_init__(self):
        if self.kind not in KINDS or not math.isfinite(self.at_s) or (self.item_id is None) != (self.kind == "exit"):
            raise ValueError("Invalid ledger event")


@dataclass(frozen=True)
class Holding:
    item_id: str
    person: int | None
    state: str  # held, returned, checkout, exited
    since_s: float
    register: str | None = None
    evidence: tuple = ()
    candidates: tuple = ()  # possible holders while person is None
    till_s: float | None = None  # when it was presented at a till


class CustodyLedger:
    def __init__(self, keep_s=6*3600., max_events=100_000):
        if keep_s <= 0 or max_events < 1:
            raise ValueError("Invalid retention")
        self.keep_s, self.max_events = keep_s, max_events
        self.events, self.owners, self.revisions = {}, {}, []
        self.by_item, self.by_track, self.holdings = {}, {}, {}

    def assign(self, track, person, at_s, reason="observed"):
        """State who a track belongs to. Returns {item: (before, after)} for items that changed."""
        old = self.owners.get(track)
        if old == person:
            return {}
        self.owners[track] = person
        if old is not None:
            self.revisions.append(dict(at_s=at_s, track=track, old=old, new=person, reason=reason))
        exits = any(self.events[e].kind == "exit" for e in self.by_track.get(track, ()))
        touched = {self.events[e].item_id for e in self.by_track.get(track, ()) if self.events[e].item_id}
        if exits:  # an exit applies to whatever that person was holding
            touched |= {item for item, h in self.holdings.items() if {old, person} & {h.person, *h.candidates}}
        return self._recompute(touched)

    def add(self, event):
        """Record evidence once. Late events are placed by capture time."""
        known = self.events.get(event.event_id)
        if known is not None:
            if known != event:
                raise ValueError(f"Conflicting evidence for {event.event_id}")
            return {}
        self.events[event.event_id] = event
        for track in (event.track, *event.alternates):
            self.by_track.setdefault(track, []).append(event.event_id)
        if event.item_id:
            self.by_item.setdefault(event.item_id, []).append(event.event_id)
            return self._recompute({event.item_id})
        person = self.owners.get(event.track)
        return self._recompute({i for i, h in self.holdings.items() if person in (h.person, *h.candidates)}
                               if person is not None else set())

    def _recompute(self, items):
        changes = {}
        for item in sorted(items):
            before, after = self.holdings.get(item), self._replay(item)
            if after is None:
                self.holdings.pop(item, None)
            else:
                self.holdings[item] = after
            if before != after:
                changes[item] = before, after
        return changes

    def _replay(self, item):
        rows = sorted((self.events[e] for e in self.by_item.get(item, ())), key=lambda e: (e.at_s, e.event_id))
        holding = None
        for index, event in enumerate(rows):
            person = self.owners.get(event.track)
            evidence = (*holding.evidence, event.event_id) if holding else (event.event_id,)
            if event.kind in ("take", "transfer"):
                people = sorted({self.owners.get(k) for k in (event.track, *event.alternates)}-{None})
                # Several possible takers stay possible; nobody is picked.
                holding = Holding(item, people[0] if len(people) == 1 else None, "held", event.at_s, None, evidence,
                                  tuple(people) if len(people) > 1 else ())
            elif holding is None:
                continue  # a return or checkout with no known take changes nothing
            elif event.kind == "return":
                holding = Holding(item, None, "returned", event.at_s, None, evidence)
            elif holding.state != "returned":
                settled = holding.person is not None or person in holding.candidates
                holding = Holding(item, holding.person if holding.person is not None else person if settled else None,
                                  "checkout", event.at_s, event.register, evidence, () if settled else holding.candidates,
                                  event.at_s)
            until = rows[index+1].at_s if index+1 < len(rows) else math.inf
            left = self._exit(holding, event.at_s, until) if holding.state in ("held", "checkout") else None
            if left:
                holding = Holding(item, holding.person, "exited", left.at_s, holding.register, (*evidence, left.event_id),
                                  holding.candidates, holding.till_s)
        return holding

    def _exit(self, holding, start, until):
        """The exit that takes the item out. With several candidates, only once all have left."""
        people = (holding.person,) if holding.person is not None else holding.candidates
        last = None
        for person in people:
            found = [e for e in self.events.values() if e.kind == "exit" and start <= e.at_s < until
                     and self.owners.get(e.track) == person]
            if not found:
                return None
            first = min(found, key=lambda e: e.at_s)
            last = first if last is None or first.at_s > last.at_s else last
        return last

    def prune(self, now):
        """Forget items whose evidence is entirely older than the retention limit."""
        old = [item for item, ids in self.by_item.items() if max(self.events[e].at_s for e in ids) < now-self.keep_s]
        excess = len(self.events)-self.max_events
        for item in sorted(self.by_item, key=lambda i: max(self.events[e].at_s for e in self.by_item[i])):
            if excess <= 0:
                break
            if item not in old:
                old.append(item)
            excess -= len(self.by_item[item])
        for item in old:
            for event_id in self.by_item.pop(item):
                self._drop(event_id)
            self.holdings.pop(item, None)
        for event_id in [e for e, v in self.events.items() if v.kind == "exit" and v.at_s < now-self.keep_s]:
            self._drop(event_id)
        # A visible track is stated again on its next frame.
        self.owners = {track: who for track, who in self.owners.items() if track in self.by_track}
        self.revisions = self.revisions[-10_000:]
        return old

    def _drop(self, event_id):
        event = self.events.pop(event_id)
        for track in (event.track, *event.alternates):
            self.by_track[track].remove(event_id)
            if not self.by_track[track]:
                del self.by_track[track]
