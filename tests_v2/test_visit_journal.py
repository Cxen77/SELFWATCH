"""Tests for the visit journal connecting identity, custody and geometry."""
import unittest
from selfwatch_v2.visit_journal import (
    VisitJournal, VisitEvent, EventKind, VisitStatus
)


class VisitJournalTests(unittest.TestCase):
    def test_complete_visit_lifecycle(self):
        journal = VisitJournal()
        journal.record_enter(1, 0.0, "cam0")
        journal.record_pickup(1, "item-A", 2.0, "cam0")
        journal.record_handoff(1, 3.0, "cam0", "cam1")
        journal.record_putback(1, "item-A", 5.0, "cam1")
        visit = journal.record_exit(1, 10.0, "cam1")

        self.assertEqual(visit.status, VisitStatus.EXITED)
        self.assertEqual(visit.duration_s, 10.0)
        self.assertEqual(visit.cameras_seen, {"cam0", "cam1"})
        self.assertFalse(visit.needs_review)
        self.assertEqual(len(journal.active), 0)
        self.assertEqual(len(journal.completed), 1)

    def test_exit_with_unresolved_needs_review(self):
        journal = VisitJournal()
        journal.record_enter(2, 0.0, "cam0")
        journal.record_pickup(2, "item-B", 1.0, "cam0")
        # Item not returned or settled
        event = VisitEvent(EventKind.CUSTODY_CHANGE, 8.0, "cam1",
                           global_id=2, item_id="item-B",
                           details={"state": "unresolved"})
        journal.record(event)
        journal.record_exit(2, 10.0, "cam1")

        self.assertEqual(len(journal.get_visits_needing_review()), 1)
        summary = journal.completed[0].summary()
        self.assertTrue(summary["needs_review"])
        self.assertEqual(summary["items_unresolved"], ["item-B"])

    def test_timeout_expires_stale_visits(self):
        journal = VisitJournal(timeout_s=60.0)
        journal.record_enter(3, 0.0, "cam0")
        expired = journal.tick(100.0)
        self.assertEqual(len(expired), 1)
        self.assertEqual(expired[0].status, VisitStatus.TIMED_OUT)
        self.assertEqual(len(journal.active), 0)

    def test_active_visit_not_expired(self):
        journal = VisitJournal(timeout_s=60.0)
        journal.record_enter(4, 50.0, "cam0")
        expired = journal.tick(100.0)
        self.assertEqual(len(expired), 0)
        self.assertEqual(len(journal.active), 1)

    def test_multiple_concurrent_visits(self):
        journal = VisitJournal()
        journal.record_enter(10, 0.0, "cam0")
        journal.record_enter(20, 1.0, "cam0")
        journal.record_pickup(10, "x", 2.0, "cam0")
        journal.record_pickup(20, "y", 3.0, "cam1")

        self.assertEqual(len(journal.active), 2)
        self.assertEqual(journal.active[10].items_carried, {"x"})
        self.assertEqual(journal.active[20].items_carried, {"y"})

    def test_capacity_bound(self):
        journal = VisitJournal(max_completed=3)
        for gid in range(10):
            journal.record_enter(gid, float(gid), "cam0")
            journal.record_exit(gid, float(gid) + 1, "cam0")
        self.assertEqual(len(journal.completed), 3)

    def test_settled_item_removed_from_carried(self):
        journal = VisitJournal()
        journal.record_enter(5, 0.0, "cam0")
        journal.record_pickup(5, "item-C", 1.0, "cam0")
        self.assertEqual(journal.active[5].items_carried, {"item-C"})

        event = VisitEvent(EventKind.CUSTODY_CHANGE, 5.0, "cam0",
                           global_id=5, item_id="item-C",
                           details={"state": "settled"})
        journal.record(event)
        self.assertEqual(journal.active[5].items_carried, set())
        self.assertEqual(journal.active[5].items_settled, {"item-C"})

    def test_snapshot_format(self):
        journal = VisitJournal()
        journal.record_enter(1, 0.0, "cam0")
        snapshot = journal.snapshot()
        self.assertEqual(snapshot["active_visits"], 1)
        self.assertEqual(snapshot["completed_visits"], 0)
        self.assertEqual(len(snapshot["active"]), 1)

    def test_event_requires_finite_timestamp(self):
        import math
        with self.assertRaises(ValueError):
            VisitEvent(EventKind.ENTER, float('inf'), "cam0", global_id=1)

    def test_putback_moves_item_from_carried_to_returned(self):
        journal = VisitJournal()
        journal.record_enter(6, 0.0, "cam0")
        journal.record_pickup(6, "item-D", 1.0, "cam0")
        journal.record_putback(6, "item-D", 3.0, "cam0")
        visit = journal.active[6]
        self.assertNotIn("item-D", visit.items_carried)
        self.assertIn("item-D", visit.items_returned)


if __name__ == "__main__":
    unittest.main()
