"""Rolling live recordings and clearing of saved sessions, on temporary folders."""
import http.client
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from selfwatch_v2.contracts import FrameRef, Observation
from selfwatch_v2.sessions import Recording, clear_sessions, list_sessions
from selfwatch_v2.store import ObservationStore
from tests_v2 import test_studio

A, B, C = ("studio-"+letter*16 for letter in "abc")


def observation(index, at):
    frame = FrameRef("A", "session", index, at, at, 64, 48, "fixture", "fixture")
    return Observation(frame, (), "fixture", "segment", 1.)


def record(item, image):
    point = [item.frame.captured_at_s, 1.23456, 2.34567]
    return dict(item.to_dict(), image=image, observation_id=item.frame.observation_id, timings={},
        tracks=[dict(camera_id="A", local_id=1, global_id=7, hits=3, status="confirmed", candidates=[[7, .9]],
                     trajectory=[point]*30, instance_index=0)],
        identity_memory=[], identity_audit=dict(large="x"*1000), appearance_diagnostics=[dict(large="y"*1000)])


class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.output = Path(self.temp.name)
        (self.output/"images").mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def fill(self, store, retain_s, count=200):
        recording = Recording(self.output, store, retain_s)
        for index in range(count):
            item = observation(index, 100+index*.1)
            store.append(item)
            name = recording.next_image()
            (self.output/name).write_bytes(b"jpeg")
            recording.append(record(item, name))
        return recording

    def test_rolling_window_bounds_memory_images_and_database(self):
        with ObservationStore(self.output/"o.sqlite") as store:
            recording = self.fill(store, 2.)
            rows = sum(1 for _ in store.records())
        self.assertEqual(recording.count, 200)
        self.assertLessEqual(len(recording.frames), 21)
        self.assertLessEqual(rows, 21+50)  # the database is pruned every five seconds
        recording.write_review(dict(name="n", frames=[], identity={"links": []}))
        data = json.loads((self.output/"data.json").read_text(encoding="utf-8"))
        self.assertEqual({f["image"] for f in data["frames"]},
                         {f"images/{p.name}" for p in (self.output/"images").iterdir()})
        self.assertEqual(data["frames"][-1]["frame"]["frame_index"], 199)
        self.assertEqual(data["identity"], {"links": []})
        self.assertEqual(data["frames"][0]["tracks"][0]["global_id"], 7)
        self.assertLessEqual(len(data["frames"][0]["tracks"][0]["trajectory"]), 8)

    def test_limited_session_keeps_every_complete_record(self):
        with ObservationStore(self.output/"o.sqlite") as store:
            recording = self.fill(store, None, 60)
        recording.write_review(dict(frames=[]))
        data = json.loads((self.output/"data.json").read_text(encoding="utf-8"))
        self.assertEqual(len(data["frames"]), 60)
        self.assertEqual(len(data["frames"][0]["identity_audit"]["large"]), 1000)
        self.assertEqual(len(list((self.output/"images").iterdir())), 60)

    def test_open_picture_is_deleted_later(self):
        real, blocked = Path.unlink, {"on": True}

        def unlink(path, *args, **kwargs):
            if blocked["on"] and path.name == "000000.jpg":
                raise PermissionError("open")
            return real(path, *args, **kwargs)
        with ObservationStore(self.output/"o.sqlite") as store, patch.object(Path, "unlink", unlink):
            recording = self.fill(store, 1., 30)
            self.assertTrue((self.output/"images/000000.jpg").exists())
            blocked["on"] = False
            item = observation(30, 103.)
            name = recording.next_image()
            (self.output/name).write_bytes(b"jpeg")
            recording.append(record(item, name))
        self.assertFalse((self.output/"images/000000.jpg").exists())


def make_sessions(root):
    (root/"docs").mkdir()
    (root/"docs/LOG.md").write_text(f"Evidence: runs/{A}/", encoding="utf-8")
    for name in (A, B, C, "research-result"):
        (root/"runs"/name).mkdir(parents=True)
        (root/"runs"/name/"data.json").write_text("{}", encoding="utf-8")


class ClearTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        make_sessions(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_only_sessions_are_listed_and_evidence_is_locked(self):
        rows = {r["id"]: r["locked"] for r in list_sessions(self.root, B)}
        self.assertEqual(rows, {A: "Cited in research", B: "In use", C: None})

    def test_deletes_exactly_the_named_session(self):
        result = clear_sessions(self.root, [C])
        self.assertEqual((result["deleted"], result["failed"], result["freed_bytes"]), ([C], [], 2))
        self.assertEqual({p.name for p in (self.root/"runs").iterdir()}, {A, B, "research-result"})

    def test_locked_unknown_or_unsafe_names_delete_nothing(self):
        for names, active in (([C, A], None), ([C, B], B), ([C, "research-result"], None), ([C, "../docs"], None),
                              ([C, "studio-"+"d"*16], None), ([], None), (C, None), ([None], None)):
            with self.assertRaises(ValueError):
                clear_sessions(self.root, names, active)
        self.assertEqual(len(list((self.root/"runs").iterdir())), 4)


class SessionHttpTests(unittest.TestCase):
    setUp, tearDown, request = (getattr(test_studio.StudioHttpTests, name) for name in ("setUp", "tearDown", "request"))

    def test_clear_needs_the_token_and_refuses_the_running_session(self):
        _, job = self.request("/api/start", json.dumps(dict(kind="browser", cameras=["A"], retain_minutes=10)))
        body = json.dumps(dict(ids=[job["run_id"]]))
        self.assertEqual(self.request("/api/sessions/clear", body, token=False)[0], 403)
        self.assertEqual(self.request("/api/sessions/clear", body)[0], 400)
        _, listed = self.request("/api/sessions")
        self.assertEqual(listed["sessions"][0]["locked"], "In use")
        self.request("/api/stop", "{}")
        self.studio.future.result(timeout=2)
        self.assertEqual(self.request("/api/sessions/clear", body)[1]["deleted"], [job["run_id"]])
        self.assertEqual(self.request("/api/sessions")[1]["sessions"], [])

    def test_requests_reuse_one_connection_and_errors_close_it(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)
        sockets = set()
        for path in ("/api/state", "/api/sessions", "/portal.js", "/api/state"):
            connection.request("GET", path)
            response = connection.getresponse()
            response.read()
            self.assertEqual(response.status, 200)
            sockets.add(connection.sock.getsockname())
        self.assertEqual(len(sockets), 1)
        connection.request("POST", "/api/start", b"{}")  # rejected before the body is read
        response = connection.getresponse()
        response.read()
        self.assertEqual((response.status, response.getheader("Connection")), (403, "close"))
        connection.close()

    def test_site_routes_apply_only_when_every_camera_is_listed(self):
        (self.root/"config").mkdir()
        (self.root/"config/camera_routes.json").write_text(json.dumps([dict(source="A", destination="B", typical_s=10.,
            spread_s=1., min_s=6., max_s=14.)]), encoding="utf-8")
        self.studio.start(dict(kind="browser", cameras=["A", "B"]))
        self.assertEqual(list(self.studio.job["routes"]), [("A", "B")])
        self.studio.stop()
        self.studio.future.result(timeout=2)
        self.studio.start(dict(kind="browser", cameras=["A", "C"]))
        self.assertIsNone(self.studio.job["routes"])

    def test_window_is_live_only_and_replaces_the_frame_limit(self):
        for spec in (dict(kind="sample", retain_minutes=10), dict(kind="browser", cameras=["A"], retain_minutes=7),
                     dict(kind="browser", cameras=["A"], retain_minutes=True)):
            self.assertEqual(self.request("/api/start", json.dumps(spec))[0], 400)
        self.studio.start(dict(kind="browser", cameras=["A"], retain_minutes=10))
        state = self.studio.state()
        self.assertEqual((state["limit"], state["retain_minutes"]), (None, 10))


if __name__ == "__main__":
    unittest.main()
