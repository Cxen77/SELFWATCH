"""Tests for the item custody state machine."""
import math
import unittest
from selfwatch_v2.custody import (
    CustodyTracker, CustodyState, CustodyEvidence, CustodyRecord
)


def evidence(camera="cam0", time=1.0, source="detector", confidence=1.0):
    return CustodyEvidence(camera, time, source, confidence)


class CustodyStateTests(unittest.TestCase):
    def test_full_lifecycle_shelf_to_settled(self):
        tracker = CustodyTracker()
        tracker.register_shelf_item("item-1", evidence(time=0.0))
        self.assertEqual(tracker.items["item-1"].state, CustodyState.SHELF)

        tracker.observe_pickup("item-1", "person-A", evidence(time=1.0))
        self.assertEqual(tracker.items["item-1"].state, CustodyState.OBSERVED)
        self.assertEqual(tracker.items["item-1"].person_id, "person-A")

        tracker.observe_checkout("item-1", evidence(time=5.0))
        self.assertEqual(tracker.items["item-1"].state, CustodyState.CHECKOUT)

        tracker.confirm_settlement("item-1", evidence(time=6.0, source="pos"))
        self.assertEqual(tracker.items["item-1"].state, CustodyState.SETTLED)
        self.assertEqual(len(tracker.items["item-1"].history), 4)

    def test_occlusion_then_reappearance(self):
        tracker = CustodyTracker()
        tracker.register_shelf_item("item-2", evidence(time=0.0))
        tracker.observe_pickup("item-2", "person-B", evidence(time=1.0))
        tracker.observe_occlusion("item-2", evidence(time=2.0))
        self.assertEqual(tracker.items["item-2"].state, CustodyState.INFERRED)

        # Person reappears with item
        tracker.observe_pickup("item-2", "person-B", evidence(time=3.0))
        self.assertEqual(tracker.items["item-2"].state, CustodyState.OBSERVED)

    def test_return_clears_person(self):
        tracker = CustodyTracker()
        tracker.register_shelf_item("item-3", evidence(time=0.0))
        tracker.observe_pickup("item-3", "person-C", evidence(time=1.0))
        tracker.observe_return("item-3", evidence(time=3.0))
        self.assertEqual(tracker.items["item-3"].state, CustodyState.RETURNED)
        self.assertIsNone(tracker.items["item-3"].person_id)

    def test_exit_without_settlement_produces_unresolved(self):
        tracker = CustodyTracker()
        tracker.register_shelf_item("item-4", evidence(time=0.0))
        tracker.observe_pickup("item-4", "person-D", evidence(time=1.0))
        tracker.observe_occlusion("item-4", evidence(time=2.0))
        unresolved = tracker.person_exited("person-D", evidence(time=10.0))
        self.assertEqual(len(unresolved), 1)
        self.assertEqual(unresolved[0].state, CustodyState.UNRESOLVED)

    def test_unresolved_can_be_settled_by_pos(self):
        tracker = CustodyTracker()
        tracker.observe_pickup("item-5", "person-E", evidence(time=1.0))
        tracker.observe_occlusion("item-5", evidence(time=2.0))
        tracker.person_exited("person-E", evidence(time=10.0))
        self.assertEqual(tracker.items["item-5"].state, CustodyState.UNRESOLVED)

        tracker.confirm_settlement("item-5", evidence(time=12.0, source="pos"))
        self.assertEqual(tracker.items["item-5"].state, CustodyState.SETTLED)

    def test_timeout_moves_inferred_to_unknown(self):
        tracker = CustodyTracker(occlusion_timeout_s=3.0)
        tracker.observe_pickup("item-6", "person-F", evidence(time=1.0))
        tracker.observe_occlusion("item-6", evidence(time=2.0))
        timed_out = tracker.tick(6.0)
        self.assertEqual(len(timed_out), 1)
        self.assertEqual(timed_out[0].state, CustodyState.UNKNOWN)

    def test_timeout_does_not_affect_observed(self):
        tracker = CustodyTracker(occlusion_timeout_s=3.0)
        tracker.observe_pickup("item-7", "person-G", evidence(time=1.0))
        timed_out = tracker.tick(10.0)
        self.assertEqual(len(timed_out), 0)
        self.assertEqual(tracker.items["item-7"].state, CustodyState.OBSERVED)

    def test_invalid_transition_raises(self):
        tracker = CustodyTracker()
        tracker.register_shelf_item("item-8", evidence(time=0.0))
        # Public methods guard states and return None for inapplicable calls.
        self.assertIsNone(tracker.observe_checkout("item-8", evidence(time=1.0)))
        # Direct _transition enforces the valid-edges map.
        record = tracker.items["item-8"]
        with self.assertRaises(ValueError):
            tracker._transition(record, CustodyState.CHECKOUT, evidence(time=2.0))

    def test_evidence_requires_finite_values(self):
        with self.assertRaises(ValueError):
            CustodyEvidence("cam", float('inf'), "detector")
        with self.assertRaises(ValueError):
            CustodyEvidence("cam", 1.0, "detector", confidence=0.0)
        with self.assertRaises(ValueError):
            CustodyEvidence("cam", 1.0, "detector", confidence=1.5)

    def test_summary_reflects_current_state(self):
        tracker = CustodyTracker()
        tracker.register_shelf_item("a", evidence(time=0.0))
        tracker.observe_pickup("b", "p1", evidence(time=1.0))
        summary = tracker.summary()
        self.assertEqual(len(summary), 2)
        states = {s["item_id"]: s["state"] for s in summary}
        self.assertEqual(states["a"], "shelf")
        self.assertEqual(states["b"], "observed")

    def test_multiple_items_same_person(self):
        tracker = CustodyTracker()
        tracker.observe_pickup("x", "person-H", evidence(time=1.0))
        tracker.observe_pickup("y", "person-H", evidence(time=1.5))
        tracker.observe_occlusion("x", evidence(time=2.0))
        tracker.observe_occlusion("y", evidence(time=2.0))
        unresolved = tracker.person_exited("person-H", evidence(time=10.0))
        self.assertEqual(len(unresolved), 2)
        self.assertTrue(all(r.state == CustodyState.UNRESOLVED for r in unresolved))

    def test_idempotent_shelf_registration(self):
        tracker = CustodyTracker()
        tracker.register_shelf_item("item-9", evidence(time=0.0))
        tracker.register_shelf_item("item-9", evidence(time=1.0))
        self.assertEqual(len(tracker.items["item-9"].history), 1)

    def test_checkout_exit_produces_unresolved(self):
        tracker = CustodyTracker()
        tracker.observe_pickup("item-10", "person-I", evidence(time=1.0))
        tracker.observe_checkout("item-10", evidence(time=5.0))
        unresolved = tracker.person_exited("person-I", evidence(time=10.0))
        self.assertEqual(len(unresolved), 1)
        self.assertEqual(unresolved[0].state, CustodyState.UNRESOLVED)


if __name__ == "__main__":
    unittest.main()
