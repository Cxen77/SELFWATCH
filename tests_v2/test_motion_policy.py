from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.select_motion_policy import select
from selfwatch_v2.mot_continuity import MOTION_CASES, build_tracker, strided_truth
from selfwatch_v2.motion_guard import LIVE_POLICY, POLICIES, MotionGuard
from selfwatch_v2.studio import Studio


def report(**cases):
    return dict(results={k: dict(summary=dict(zip(("IDF1", "HOTA", "IDSW"), v))) for k, v in cases.items()})


class MotionPolicyTest(unittest.TestCase):
    def test_selection_uses_both_rates_and_only_shared_motion_cases(self):
        slow = report(motion=(.5, .5, 9), motion_birth40=(.7, .6, 12), baseline=(.9, .9, 0))
        fast = report(motion=(.6, .5, 9), motion_birth40=(.5, .5, 12), motion_birth30=(.9, .9, 1))
        self.assertEqual(select([slow, fast]), "motion_birth40")
        with self.assertRaises(ValueError):
            select([report(baseline=(.9, .9, 0))])

    def test_ties_prefer_fewer_switches(self):
        self.assertEqual(select([report(motion=(.5, .5, 9), motion_full=(.5, .5, 3))]), "motion_full")

    def test_strided_truth_keeps_every_nth_label_and_renumbers(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"S/gt").mkdir(parents=True)
            (root/"S/gt/gt.txt").write_text("".join(f"{i},7,1,2,3,4,1,1,.5\n" for i in range(1, 8)))
            truth, frames = strided_truth(root, "S", 7, 3, root/"out")
            rows = (truth/"S/gt/gt.txt").read_text().splitlines()
        self.assertEqual(frames, 3)
        self.assertEqual([row.split(",")[0] for row in rows], ["1", "2", "3"])
        self.assertTrue(all(row.endswith("7,1,2,3,4,1,1,.5") for row in rows))

    def test_named_cases_build_and_live_default_exists(self):
        self.assertEqual(set(MOTION_CASES), set(POLICIES))
        self.assertIsInstance(build_tracker("motion"), MotionGuard)
        self.assertEqual(MotionGuard().policy_name, LIVE_POLICY)

    def test_portal_tracker_choice_is_validated(self):
        with TemporaryDirectory() as folder:
            studio = Studio(folder, worker=lambda job: None)
            self.assertEqual(studio.tracker, "motion")
            studio.close()
            with self.assertRaises(ValueError):
                Studio(folder, worker=lambda job: None, tracker="other")


if __name__ == "__main__":
    unittest.main()
