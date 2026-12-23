"""Interaction evidence, correctable custody, and till reconciliation."""
import unittest

from selfwatch_v2.contracts import FrameRef, Instance, Observation
from selfwatch_v2.custody_ledger import CustodyLedger, LedgerEvent
from selfwatch_v2.interaction import InteractionDetector, hands
from selfwatch_v2.item_tracks import ItemTracks
from selfwatch_v2.pos_simulator import simulate
from selfwatch_v2.pos import Till, Transaction, review
from selfwatch_v2.visit_engine import VisitEngine


def person(wrist=None, elbow_offset=(-60, 0)):
    """A person whose right palm lands 20 px beyond the wrist."""
    points = [(0., 0., 0.)]*17
    if wrist:
        points[10] = (*map(float, wrist), .9)
        points[8] = (float(wrist[0]+elbow_offset[0]), float(wrist[1]+elbow_offset[1]), .9)
    return Instance((0, 0, 100, 300), .9, 0, "person", keypoints_xyc=tuple(points))


def item(x, y=100, name="milk-1"):
    return dict(item_id=name, box_xyxy=(x-10, y-10, x+10, y+10))


class InteractionTests(unittest.TestCase):
    def play(self, detector, start, steps, camera="a"):
        """steps: (count, people, item x). Ten frames per second."""
        events, now = [], start
        for count, people, x in steps:
            for _ in range(count):
                events += detector.update(camera, now, people, [item(x)])
                now = round(now+.1, 3)
        return events, now

    def test_hand_scale_comes_from_the_forearm(self):
        self.assertEqual(hands(person((200, 100))), [(220., 100., 36.)])
        self.assertEqual(hands(person()), [])

    def test_take_then_put_back(self):
        d = InteractionDetector()
        near, away = {1: person((180, 100))}, {1: person((20, 100))}
        events, now = self.play(d, 0., [(5, away, 200), (5, near, 200)])
        self.assertEqual(events, [])  # touching without moving is not a take
        events, now = self.play(d, now, [(5, {1: person((380, 100))}, 400)])
        self.assertEqual([(e["kind"], e["person"]) for e in events], [("take", 1)])
        events, now = self.play(d, now, [(8, away, 200)])
        self.assertEqual([(e["kind"], e["at_home"]) for e in events], [("return", True)])

    def test_passing_hand_and_unseen_origin_give_no_event(self):
        d = InteractionDetector()
        away, near = {1: person((20, 100))}, {1: person((380, 100))}
        self.assertEqual(self.play(d, 0., [(5, away, 200), (2, near, 400)])[0], [])  # 0.1 s of contact
        self.assertEqual(self.play(InteractionDetector(), 0., [(10, near, 400)])[0], [])

    def test_two_hands_on_one_item_abstain_then_hand_over(self):
        d = InteractionDetector()
        away, one, two = {1: person((20, 100))}, person((380, 100)), person((420, 100), (60, 0))
        events, now = self.play(d, 0., [(5, away, 200), (6, {1: one, 2: two}, 400)])
        self.assertEqual([(e["kind"], e["person"], e["candidates"]) for e in events], [("take", None, (1, 2))])
        events, _ = self.play(d, now, [(6, {2: two}, 400)])  # person 2 is left holding it
        self.assertEqual([(e["kind"], e["person"]) for e in events], [("take", 2)])
        d = InteractionDetector()
        events, _ = self.play(d, 0., [(5, away, 200), (5, {1: one}, 400), (3, {1: one, 2: two}, 400), (8, {2: two}, 400)])
        self.assertEqual([(e["kind"], e["person"]) for e in events], [("take", 1), ("transfer", 2)])

    def test_second_camera_does_not_repeat_the_take(self):
        d = InteractionDetector()
        away, near = {1: person((20, 100))}, {1: person((380, 100))}
        events = []
        for step in range(12):
            for offset, camera in enumerate("ab"):
                events += d.update(camera, step*.1+offset*.01, away if step < 5 else near, [item(200 if step < 5 else 400)])
        self.assertEqual([e["kind"] for e in events], ["take"])


A, B, C = ("a", "e", 1), ("b", "e", 1), ("b", "e", 2)


def event(name, kind, at, track, item_id="milk-1", register=None):
    return LedgerEvent(name, kind, at, track, None if kind == "exit" else item_id, register)


class LedgerTests(unittest.TestCase):
    def test_wrong_identity_is_corrected_without_touching_other_items(self):
        ledger = CustodyLedger()
        for track, who in ((A, 1), (B, 1), (C, 3)):
            ledger.assign(track, who, 0.)
        ledger.add(event("e1", "take", 1., A))
        ledger.add(event("e2", "take", 5., B, "tea-1"))
        ledger.add(event("e3", "take", 5., C, "rice-1"))
        ledger.add(event("e4", "exit", 9., B))
        self.assertEqual({i: (h.person, h.state) for i, h in ledger.holdings.items()},
                         {"milk-1": (1, "exited"), "tea-1": (1, "exited"), "rice-1": (3, "held")})
        changed = ledger.assign(B, 2, 10., "split")  # track B was somebody else
        self.assertEqual(set(changed), {"milk-1", "tea-1"})
        self.assertEqual((ledger.holdings["milk-1"].person, ledger.holdings["milk-1"].state), (1, "held"))
        self.assertEqual((ledger.holdings["tea-1"].person, ledger.holdings["tea-1"].state), (2, "exited"))
        ledger.assign(B, 1, 11., "undo")
        self.assertEqual(ledger.holdings["milk-1"].state, "exited")
        self.assertEqual(len(ledger.events), 4)
        self.assertEqual([r["new"] for r in ledger.revisions], [2, 1])

    def test_repeats_conflicts_and_late_evidence(self):
        ledger = CustodyLedger()
        ledger.assign(A, 1, 0.)
        ledger.add(event("e1", "take", 1., A))
        ledger.add(event("e3", "exit", 9., A))
        self.assertEqual(ledger.add(event("e1", "take", 1., A)), {})
        with self.assertRaises(ValueError):
            ledger.add(event("e1", "take", 2., A))
        ledger.add(event("e2", "return", 5., A))  # arrives after the exit, happened before it
        self.assertEqual(ledger.holdings["milk-1"].state, "returned")

    def test_unclear_take_keeps_both_candidates_until_evidence_settles_it(self):
        ledger = CustodyLedger()
        ledger.assign(A, 1, 0.)
        ledger.assign(B, 2, 0.)
        ledger.add(LedgerEvent("e1", "take", 1., A, "milk-1", None, (B,)))
        self.assertEqual((ledger.holdings["milk-1"].person, ledger.holdings["milk-1"].candidates), (None, (1, 2)))
        ledger.add(event("x1", "exit", 5., A))
        self.assertEqual(ledger.holdings["milk-1"].state, "held")  # the other candidate is still inside
        ledger.add(event("x2", "exit", 8., B))
        holding = ledger.holdings["milk-1"]
        self.assertEqual((holding.state, holding.since_s, holding.candidates), ("exited", 8., (1, 2)))
        self.assertEqual(review(ledger.holdings, {"milk-1": "milk"}, Till(), 500.)["milk-1"]["candidates"], (1, 2))
        ledger.assign(B, 1, 9.)  # both tracks were one person after all
        self.assertEqual((ledger.holdings["milk-1"].person, ledger.holdings["milk-1"].candidates), (1, ()))
        other = CustodyLedger()
        other.assign(A, 1, 0.)
        other.assign(B, 2, 0.)
        other.add(LedgerEvent("e1", "take", 1., A, "milk-1", None, (B,)))
        other.add(event("c1", "checkout", 3., B, register="r1"))  # the one who pays settles it
        self.assertEqual((other.holdings["milk-1"].person, other.holdings["milk-1"].candidates), (2, ()))
        other.prune(10**6)
        self.assertEqual(other.by_track, {})

    def test_retention_is_bounded(self):
        ledger = CustodyLedger(keep_s=100., max_events=10)
        ledger.assign(A, 1, 0.)
        for i in range(30):
            ledger.add(event(f"t{i}", "take", float(i), A, f"item-{i}"))
        ledger.prune(30.)
        self.assertEqual(len(ledger.events), 10)
        self.assertIn("item-29", ledger.holdings)
        ledger.prune(500.)
        self.assertEqual((ledger.events, ledger.holdings, ledger.by_track, ledger.owners), ({}, {}, {}, {}))


class TillTests(unittest.TestCase):
    def setUp(self):
        self.ledger, self.till = CustodyLedger(), Till()
        for number, name in enumerate(("milk-1", "milk-2", "tea-1")):
            track = ("a", "e", number)
            self.ledger.assign(track, number+1, 0.)
            self.ledger.add(event(f"take{number}", "take", 10., track, name))
            self.ledger.add(event(f"till{number}", "checkout", 100., track, name, "r1"))
        self.skus = {"milk-1": "milk", "milk-2": "milk", "tea-1": "tea"}

    def leave(self):
        for number in range(3):
            self.ledger.add(event(f"exit{number}", "exit", 200., ("a", "e", number)))

    def status(self, now):
        return {i: r["status"] for i, r in review(self.ledger.holdings, self.skus, self.till, now).items()}

    def test_one_payment_for_a_group_and_a_partial_basket(self):
        self.assertEqual(set(self.status(110.).values()), {"pending"})
        self.till.receive(Transaction("t", 0, "r1", 120., (("milk", 2),)))
        self.leave()
        self.assertEqual(self.status(210.), {"milk-1": "paid", "milk-2": "paid", "tea-1": "pending"})
        self.assertEqual(self.status(300.)["tea-1"], "needs_review")

    def test_one_paid_unit_explains_only_one_item(self):
        self.till.receive(Transaction("t", 0, "r1", 120., (("milk", 1), ("tea", 1))))
        self.leave()
        self.assertEqual(sorted(self.status(300.).values()), ["needs_review", "paid", "paid"])

    def test_late_cancelled_reversed_and_repeated_messages(self):
        self.leave()
        self.assertEqual(set(self.status(300.).values()), {"needs_review"})
        paid = Transaction("t", 1, "r1", 120., (("milk", 2), ("tea", 1)))
        self.assertTrue(self.till.receive(paid))
        self.assertFalse(self.till.receive(paid))
        self.assertFalse(self.till.receive(Transaction("t", 0, "r1", 120., (("milk", 1),))))
        self.assertEqual(set(self.status(301.).values()), {"paid"})
        self.till.receive(Transaction("t", 2, "r1", 120., (("milk", 2), ("tea", 1)), "reversed"))
        self.assertEqual(set(self.status(302.).values()), {"needs_review"})
        with self.assertRaises(ValueError):
            self.till.receive(Transaction("t", 2, "r1", 120., (("milk", 9),)))

    def test_outage_is_unknown_not_unpaid(self):
        self.leave()
        self.till.outage(90., 400., "r1")
        self.assertEqual(set(self.status(1000.).values()), {"payment_unknown"})
        self.skus.pop("tea-1")
        self.assertEqual(self.status(1000.)["tea-1"], "unknown_product")


class EngineTests(unittest.TestCase):
    def test_engine_feeds_correctable_evidence_from_capture_to_review(self):
        ledger = CustodyLedger()
        engine = VisitEngine(ledger=ledger, checkout_zones={"r1": (4, 4, 6, 6)}, exit_zones={"door": (8, 8, 10, 10)})
        index = 0

        def step(at, who, x, floor):
            nonlocal index
            index += 1
            frame = FrameRef("a", "e", index, at, at, 640, 480, "test")
            engine.step(Observation(frame, (who,), "fixture", "detect", 1.),
                        [dict(instance_index=0, local_id=1, global_id=7)], floor_positions={1: floor}, item_tracks=[item(x)])
        for i in range(12):
            step(i*.1, person((20, 100)) if i < 5 else person((380, 100)), 200 if i < 5 else 400, (1., 1.))
        self.assertEqual(ledger.holdings["milk-1"].state, "held")
        for i in range(3):  # standing at the till is one checkout, not three
            step(2.+i, person((380, 100)), 400, (5., 5.))
        self.assertEqual((ledger.holdings["milk-1"].state, ledger.holdings["milk-1"].register), ("checkout", "r1"))
        step(6., person((380, 100)), 400, (9., 9.))
        self.assertEqual([e.kind for e in ledger.events.values()], ["take", "checkout", "exit"])
        self.assertEqual(review(ledger.holdings, {"milk-1": "milk"}, Till(), 100.)["milk-1"]["status"], "needs_review")
        ledger.assign(("a", "e", 1), 8, 7.)
        self.assertEqual(ledger.holdings["milk-1"].person, 8)


class ItemAndSimulationTests(unittest.TestCase):
    def test_objects_keep_their_name_while_moving_and_people_are_ignored(self):
        follow = ItemTracks()
        def look(at, *things):
            frame = FrameRef("a", "e", int(at*10), at, at, 640, 480, "test")
            return follow(Observation(frame, tuple(Instance(box, .8, 0, label) for label, box in things), "m", "detect", 1.))
        first = look(0., ("bottle", (10, 10, 30, 50)), ("person", (0, 0, 100, 300)), ("cup", (200, 10, 220, 30)))
        self.assertEqual([i["label"] for i in first], ["bottle", "cup"])
        moved = look(.1, ("bottle", (30, 15, 50, 55)), ("cup", (200, 10, 220, 30)))
        self.assertEqual([i["item_id"] for i in moved], [i["item_id"] for i in first])
        self.assertEqual(look(.2, ("cup", (200, 10, 220, 30)))[0]["item_id"], first[1]["item_id"])
        again = look(5., ("bottle", (30, 15, 50, 55)))  # gone too long: a new name
        self.assertNotEqual(again[0]["item_id"], first[0]["item_id"])

    def test_simulated_day_is_explained_except_for_the_known_blind_spots(self):
        result = simulate(7)
        cases = result["by_case"]
        for kind in ("pay", "group", "repay", "late", "unseen_take", "partial"):
            self.assertEqual(set(cases[kind]), {"paid"}, kind)
        self.assertLessEqual(set(cases["cancel"]), {"needs_review", "payment_unknown"})
        self.assertEqual(set(cases["put_back"]), {"None"})
        self.assertEqual(set(cases["outage"]), {"payment_unknown"})
        self.assertLessEqual(set(cases.get("unpaid", {})), {"needs_review", "payment_unknown"})
        self.assertGreater(result["late_corrections"], 0)
        # Walking past the till is caught unless a spare paid unit or a till outage hides it.
        self.assertLessEqual(set(cases["walkout"]), {"needs_review", "paid_weak_match", "payment_unknown"})
        self.assertGreater(cases["walkout"]["needs_review"], sum(cases["walkout"].values())*.7)


if __name__ == "__main__":
    unittest.main()
