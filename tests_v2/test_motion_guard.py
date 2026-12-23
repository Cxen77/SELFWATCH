import unittest

import numpy as np

from selfwatch_v2.contracts import FrameRef, Instance
from selfwatch_v2.identity import SharedIdentity
from selfwatch_v2.motion_guard import MotionGuard, MotionPolicy, policy_with


def frame(index, now, camera="cam", epoch="e"):
    return FrameRef(camera, epoch, index, now, 0., 1280, 720, "test")


def person(x, y=100, score=.9, w=60, h=160):
    return Instance((x, y, x+w, y+h), score, 0, "person")


RED, BLUE = np.array([1., 0., 0.]), np.array([0., 1., 0.])


class MotionGuardTest(unittest.TestCase):
    def run_steps(self, guard, steps, hz=10.):
        """steps: list of (people, embeddings); returns {instance_index: local_id} per step."""
        output = []
        for index, (people, vectors) in enumerate(steps):
            if people is None:
                people, vectors = [], {}
            ref = frame(index, index/hz)
            guard.preview(ref, people)
            output.append({t["instance_index"]: t["local_id"] for t in guard.commit(ref, people, None, vectors)})
        return output

    def test_weak_detection_continues_but_never_starts_a_track(self):
        steps = [([person(100+5*i, score=.9 if i < 5 else .2)], {}) for i in range(10)]
        ids = self.run_steps(MotionGuard(), steps)
        self.assertEqual({row[0] for row in ids}, {1})
        self.assertEqual(self.run_steps(MotionGuard(), [([person(100, score=.3)], {})]*5), [{}]*5)

    def test_birth_needs_second_sighting_after_first_frame(self):
        steps = [([person(100)], {}), ([person(100), person(700)], {}), ([person(100), person(700)], {}),
                 ([person(100)], {})]
        ids = self.run_steps(MotionGuard(), steps)
        self.assertEqual(ids[1], {0: 1})
        self.assertEqual(ids[2], {0: 1, 1: 2})

    def test_single_frame_false_positive_is_never_published(self):
        ids = self.run_steps(MotionGuard(), [([person(100)], {}), ([person(100), person(700)], {}),
                                             ([person(100)], {}), ([person(100)], {})])
        self.assertTrue(all(row == {0: 1} for row in ids))

    def test_crossing_people_keep_ids_through_a_detection_gap(self):
        steps = []
        for i in range(21):
            people = [person(100+20*i), person(500-20*i, y=130)]
            steps.append((people if not 9 <= i <= 11 else people[1:], {}))
        ids = self.run_steps(MotionGuard(), steps)
        self.assertEqual((ids[0][0], ids[0][1]), (ids[-1][0], ids[-1][1]))

    def test_crossing_repair_undoes_a_swap_only_on_clear_appearance_votes(self):
        red, blue = np.array([1., 0.]), np.array([0., 1.])
        def play(swap, after):
            guard = MotionGuard("motion_crossing")
            def step(n, xs, vectors):
                people = [person(x) for x in xs]
                guard.preview(frame(n, n/10), people)
                return {t["instance_index"]: t["local_id"] for t in guard.commit(frame(n, n/10), people, None, vectors)}
            ids = step(0, (100, 300), {0: red, 1: blue})
            for n, x in enumerate(range(280, 100, -20), 1):  # blue walks up to red
                step(n, (100, x), {})
            self.assertEqual(len(guard.watch), 1)
            if swap:  # the association error this step exists to repair
                a, b = guard.tracks
                a.local_id, b.local_id = b.local_id, a.local_id
            for n, x in enumerate((140, 160, 180, 200, 220, 240), 10):  # apart again
                out = step(n, (100, x), after)
            return ids, out, guard
        ids, out, guard = play(True, {0: red, 1: blue})
        self.assertEqual(out, ids)
        self.assertEqual(guard.watch, {})
        ids, out, _ = play(False, {0: red, 1: blue})
        self.assertEqual(out, ids)  # a correct assignment is left alone
        ids, out, _ = play(True, {0: red})  # one person's evidence is not enough
        self.assertNotEqual(out, ids)

    def test_same_motion_is_tracked_at_seven_and_thirty_hz(self):
        for hz in (7., 30.):
            steps = [([person(100+90*i/hz)], {}) for i in range(int(4*hz))]
            self.assertEqual({row[0] for row in self.run_steps(MotionGuard(), steps, hz)}, {1})

    def test_recovery_needs_matching_unambiguous_appearance(self):
        policy = policy_with("motion", lost_s=.5, recovery_s=30.)
        gap = [(None, None)]*20
        def scenario(first, last):
            return first + gap + last
        seen = [([person(100)], {0: RED})]*3
        back = [([person(300)], {0: RED})]*3
        self.assertEqual(self.run_steps(MotionGuard(policy), scenario(seen, back))[-1], {0: 1})
        other = [([person(300)], {0: BLUE})]*3
        self.assertNotEqual(self.run_steps(MotionGuard(policy), scenario(seen, other))[-1], {0: 1})
        twins = [([person(100), person(400)], {0: RED, 1: RED})]*3
        self.assertNotIn(self.run_steps(MotionGuard(policy), scenario(twins, back))[-1][0], (1, 2))

    def test_recovery_rejects_unreachable_distance(self):
        policy = policy_with("motion", lost_s=.1, recovery_s=30.)
        steps = [([person(0)], {0: RED})]*3 + [(None, None)]*2 + [([person(1200)], {0: RED})]*3
        self.assertNotEqual(self.run_steps(MotionGuard(policy), steps)[-1], {0: 1})

    def test_scope_order_and_policy_validation(self):
        guard = MotionGuard()
        self.run_steps(guard, [([person(100)], {})]*3)
        with self.assertRaises(ValueError):
            guard.preview(frame(3, .1), [])
        with self.assertRaises(ValueError):
            guard.preview(frame(3, 9., camera="other"), [])
        ref = frame(0, 0., epoch="reconnected")
        guard.preview(ref, [person(100)])
        self.assertEqual(guard.commit(ref, [person(100)], None, {})[0]["local_id"], 1)
        with self.assertRaises(ValueError):
            MotionPolicy(low_score=.6)

    def test_held_owner_keeps_global_id_and_requests_attention(self):
        guard, identity, gids = MotionGuard(), SharedIdentity(), []
        for index in range(12):
            people = [] if 4 <= index <= 7 else [person(100)]
            ref = frame(index, index/10)
            guard.preview(ref, people)
            tracks = guard.commit(ref, people, None, {})
            identity.synchronize_memory(ref, guard.memory)
            gids += [t["global_id"] for t in identity.update(ref, tracks, {}, people)]
            if index == 5:
                self.assertEqual(len(guard.recovery_regions(frame(6, .6))), 1)
                self.assertFalse(guard.memory[0]["observed"])
        self.assertEqual(len(set(gids)), 1)


if __name__ == "__main__":
    unittest.main()
