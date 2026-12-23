"""Tests for VisitEngine: world-space decay, bystander guard, custody, and pipeline integration."""
from types import SimpleNamespace
import unittest

from selfwatch_v2.contracts import FrameRef, Instance, Observation
from selfwatch_v2.custody import CustodyState
from selfwatch_v2.pipeline import process
from selfwatch_v2.visit_engine import VisitEngine


def _kpts_with_wrist(wx, wy, conf=0.9):
    pts = [(0.0, 0.0, 0.0) for _ in range(11)]
    pts[10] = (float(wx), float(wy), float(conf))
    return tuple(pts)


def _obs(camera, idx, t, instances):
    frame = FrameRef(camera, "r", idx, t, t, 640, 480, "test")
    return Observation(frame, tuple(instances), "fixture", "detect", 1.0)


class VisitEngineTests(unittest.TestCase):
    def test_wrist_pickup_checkout_exit_and_late_settlement(self):
        engine = VisitEngine(
            checkout_zones={"pos1": (4.0, 4.0, 6.0, 6.0)},
            exit_zones={"door": (8.0, 8.0, 10.0, 10.0)},
            reach_radius_px=40.0,
            single_frame_pickup=True,
        )
        actor = Instance((100, 100, 180, 300), 0.9, 0, "person", keypoints_xyc=_kpts_with_wrist(210, 170))
        item = {"item_id": "sku-42", "box_xyxy": (200, 150, 230, 180)}
        snap0 = engine.step(
            _obs("cam0", 0, 1.0, [actor]),
            [{"instance_index": 0, "local_id": 1, "global_id": 7, "floor_xy_m": (1.0, 1.0)}],
            item_tracks=[item],
        )
        self.assertEqual(snap0["custody"][0]["state"], CustodyState.OBSERVED.value)
        self.assertEqual(snap0["review_queue"], [])

        # Blind spot: person unobserved at t=6.0 -> confidence decays cleanly
        snap1 = engine.step(_obs("cam1", 1, 6.0, []), [])
        self.assertEqual(len(snap1["active_entities"]), 1)
        self.assertLess(snap1["active_entities"][0]["confidence"], 0.4)

        # Person reaches exit without checkout/POS settlement -> needs_review
        snap2 = engine.step(
            _obs("cam1", 2, 10.0, [actor]),
            [{"instance_index": 0, "local_id": 2, "global_id": 7, "floor_xy_m": (9.0, 9.0)}],
        )
        self.assertEqual(len(snap2["review_queue"]), 1)
        self.assertEqual(snap2["review_queue"][0]["items_unresolved"], ["sku-42"])

        # Late POS reconciliation clears review trigger cleanly
        engine.record_pos_settlement("sku-42", 12.0)
        self.assertEqual(engine.snapshot()["review_queue"], [])

    def test_bystander_occlusion_suppresses_spurious_pickup(self):
        engine = VisitEngine(bystander_iou=0.35, reach_radius_px=50.0, single_frame_pickup=True)
        actor = Instance((100, 100, 200, 300), 0.9, 0, "person", keypoints_xyc=_kpts_with_wrist(215, 165))
        # Foreground bystander strongly overlaps actor and extends lower (y2=340 > 300)
        bystander = Instance((110, 110, 210, 340), 0.9, 0, "person")
        item = {"item_id": "sku-99", "box_xyxy": (205, 155, 235, 185)}
        snap = engine.step(
            _obs("cam0", 0, 1.0, [actor, bystander]),
            [
                {"instance_index": 0, "local_id": 1, "global_id": 1},
                {"instance_index": 1, "local_id": 2, "global_id": 2},
            ],
            item_tracks=[item],
        )
        self.assertEqual(snap["custody"], [])

    def test_identity_revision_migrates_custody_and_visit(self):
        engine = VisitEngine(exit_zones={"door": (8.0, 8.0, 10.0, 10.0)}, reach_radius_px=50.0, single_frame_pickup=True)
        actor = Instance((100, 100, 180, 300), 0.9, 0, "person", keypoints_xyc=_kpts_with_wrist(210, 170))
        engine.step(
            _obs("cam0", 0, 1.0, [actor]),
            [{"instance_index": 0, "local_id": 1, "global_id": 5, "floor_xy_m": (1.0, 1.0)}],
            item_tracks=[{"item_id": "item-1", "box_xyxy": (200, 160, 225, 185)}],
        )
        # Re-linked from provisional ID 5 -> canonical ID 3
        snap = engine.step(
            _obs("cam1", 1, 3.0, [actor]),
            [{"instance_index": 0, "local_id": 2, "global_id": 3, "floor_xy_m": (9.0, 9.0)}],
            identity_events=[{"old_global_id": 5, "global_id": 3, "captured_at_s": 3.0, "camera_id": "cam1"}],
        )
        self.assertEqual(snap["custody"][0]["person_id"], "3")
        self.assertEqual(len(snap["review_queue"]), 1)
        self.assertEqual(snap["review_queue"][0]["global_id"], 3)

    def test_pipeline_integration_populates_visit_snapshot(self):
        frames = [(FrameRef("cam0", "r", i, float(i), float(i), 320, 240, "test"), None) for i in range(2)]
        actor = Instance((20, 20, 80, 160), 0.9, 0, "person")
        detector = SimpleNamespace(predict=lambda f, img: (Observation(f, (actor,), "fixture", "detect", 1.0), None))
        pose = SimpleNamespace(refine=lambda obs, img: obs)
        tracker = SimpleNamespace(update=lambda f, inst: [{"instance_index": 0, "local_id": 1}])
        encoder = SimpleNamespace(extract=lambda *a: ({}, [], 0.0))
        identity = SimpleNamespace(update=lambda f, trks, *a: [dict(trks[0], global_id=42)], events=[])
        engine = VisitEngine()
        outputs = list(process(frames, detector, pose, {"cam0": tracker}, encoder, identity, parallel=False, visit_engine=engine))
        self.assertEqual(len(outputs), 2)
        last_snapshot = outputs[-1][-1]["visit_snapshot"]
        self.assertEqual(last_snapshot["active_entities"][0]["global_id"], 42)
        self.assertEqual(last_snapshot["journal"]["active_visits"], 1)


if __name__ == "__main__":
    unittest.main()
