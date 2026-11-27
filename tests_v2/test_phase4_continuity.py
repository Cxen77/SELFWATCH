"""Regression checks for the Phase 4 continuity candidates."""
from types import SimpleNamespace
import unittest

import numpy as np

from selfwatch_v2.appearance_motion import AppearanceMotion, LocalPolicy
from selfwatch_v2.contracts import Instance
from selfwatch_v2.overlap_memory import Sighting
from selfwatch_v2.transit_memory import TransitMemory, TransitPolicy


def sight(camera, number, feature=(1., 0.)):
    return Sighting((camera, "first", number), feature=np.asarray(feature) if feature else None)


class ContinuityTests(unittest.TestCase):
    def test_local_track_uses_measured_return_and_fresh_epoch(self):
        tracker = AppearanceMotion(LocalPolicy())
        box = Instance((10, 10, 50, 100), .8, 0, "person")
        frame = lambda t, epoch="first": SimpleNamespace(captured_at_s=t, stream_epoch=epoch)
        features = {0: np.asarray([1., 0.])}
        original = tracker.update(frame(0), [box], features)[0]["local_id"]
        self.assertEqual(tracker.update(frame(.5), [], {}), [])
        self.assertEqual(tracker.update(frame(1.), [box], features)[0]["local_id"], original)
        self.assertNotEqual(tracker.update(frame(0., "second"), [box], features)[0]["local_id"], original)

    def test_transit_requires_departure_and_keeps_past_assignments(self):
        tracker = TransitMemory([("a", "b")], TransitPolicy())
        a, b = sight("a", 1), sight("b", 1)
        ids = tracker.update(0., [a, b])
        first = tracker.update(.5, [b])
        later = tracker.update(1., [b])
        self.assertNotEqual(ids[a.key], ids[b.key])
        self.assertEqual(first[b.key], ids[b.key])
        self.assertEqual(later[b.key], ids[a.key])
        reunited = tracker.update(1.5, [a, b])
        self.assertEqual(reunited[a.key], ids[a.key])
        self.assertEqual(reunited[b.key], ids[b.key])

    def test_ambiguous_destinations_and_missing_features_abstain(self):
        tracker = TransitMemory([("a", "b")], TransitPolicy(confirmations=1))
        a, b, c = sight("a", 1), sight("b", 1), sight("b", 2)
        missing = sight("b", 3, feature=None)
        ids = tracker.update(0., [a])
        output = tracker.update(.5, [b, c, missing])
        self.assertEqual(len(set(output.values())), 3)
        self.assertNotIn(ids[a.key], output.values())

    def test_active_owner_and_unconfigured_direction_are_ineligible(self):
        tracker = TransitMemory([("a", "b")], TransitPolicy(confirmations=1))
        a, b = sight("a", 1), sight("b", 1)
        start = tracker.update(0., [b])
        latest = tracker.update(.5, [a])
        self.assertNotEqual(start[b.key], latest[a.key])
        together = tracker.update(1., [a, b])
        self.assertNotEqual(together[a.key], together[b.key])

    def test_transit_ema_prototype_and_same_camera_reentry(self):
        tracker = TransitMemory([("a", "a")], TransitPolicy(cosine=.75, confirmations=1, quiet_s=.2, max_transit_s=2.))
        first = sight("a", 1, feature=(1., 0.))
        ids0 = tracker.update(0., [first])
        # Second frame slightly rotated; EMA keeps stable direction
        second = sight("a", 1, feature=(.95, .31225))
        tracker.update(.2, [second])
        # Disappear at 0.4, re-enter as new local track 2 at 0.8
        tracker.update(.4, [])
        reentered = sight("a", 2, feature=(.98, .199))
        ids1 = tracker.update(.8, [reentered])
        self.assertEqual(ids1[reentered.key], ids0[first.key])

    def test_route_windows_enforce_corridor_travel_times(self):
        tracker = TransitMemory(
            [("a", "b")],
            TransitPolicy(cosine=.75, margin=.05, confirmations=1, quiet_s=.1, max_transit_s=2.),
            route_windows={("a", "b"): (1.5, 4.0)},
        )
        src = sight("a", 1, feature=(1., 0.))
        ids0 = tracker.update(0.0, [src])
        # Too fast for corridor (dt = 0.8 < 1.5) -> must abstain
        too_early = sight("b", 1, feature=(1., 0.))
        ids_early = tracker.update(0.8, [too_early])
        self.assertNotEqual(ids_early[too_early.key], ids0[src.key])
        # Within route window (dt = 2.5 in [1.5, 4.0], beyond default 2.0s) -> links
        dst = sight("b", 2, feature=(1., 0.))
        ids_valid = tracker.update(2.5, [dst])
        self.assertEqual(ids_valid[dst.key], ids0[src.key])

    def test_bipartite_assignment_matches_two_distinct_handoffs(self):
        tracker = TransitMemory(
            [("a", "b")],
            TransitPolicy(cosine=.70, margin=.08, confirmations=1, quiet_s=.2, max_transit_s=2.),
        )
        p1 = sight("a", 1, feature=(1., 0.))
        p2 = sight("a", 2, feature=(0., 1.))
        ids0 = tracker.update(0.0, [p1, p2])
        d1 = sight("b", 10, feature=(0.98, 0.199))
        d2 = sight("b", 20, feature=(0.199, 0.98))
        ids1 = tracker.update(1.0, [d1, d2])
        self.assertEqual(ids1[d1.key], ids0[p1.key])
        self.assertEqual(ids1[d2.key], ids0[p2.key])


if __name__ == "__main__":
    unittest.main()
