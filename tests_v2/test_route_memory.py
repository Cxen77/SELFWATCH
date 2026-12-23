"""Linking people across cameras that do not overlap."""
import json
import math
import unittest

import numpy as np

from selfwatch_v2.overlap_memory import Sighting
from selfwatch_v2.route_memory import Route, RouteMemory, RoutePolicy, fit_routes, routes_from_json, routes_to_json


def see(camera, number, degrees=0.):
    angle = math.radians(degrees or 0.)
    feature = None if degrees is None else np.asarray([math.cos(angle), math.sin(angle)])
    return Sighting((camera, "e", number), feature=feature)


WALK = Route(typical_s=10., spread_s=1., min_s=6., max_s=14.)


def memory(route=WALK, **policy):
    return RouteMemory({("a", "b"): route}, RoutePolicy(**policy))


class RouteMemoryTests(unittest.TestCase):
    def test_links_only_after_two_agreeing_updates(self):
        m = memory()
        first = m.update(0., [see("a", 1)])
        person = first[("a", "e", 1)]
        self.assertNotEqual(m.update(10., [see("b", 1)])[("b", "e", 1)], person)
        self.assertEqual(m.update(10.1, [see("b", 1)])[("b", "e", 1)], person)
        self.assertEqual([e["kind"] for e in m.events], ["link"])

    def test_impossibly_early_arrival_never_links_by_standing_still(self):
        m = memory(wait_s=20.)
        person = m.update(0., [see("a", 1)])[("a", "e", 1)]
        for t in np.arange(2., 14., .5):  # arrived after 2 s, still there at 10 s
            self.assertNotEqual(m.update(float(t), [see("b", 1)])[("b", "e", 1)], person)

    def test_unknown_route_and_poor_appearance_wait(self):
        m = memory()
        person = m.update(0., [see("a", 1)])[("a", "e", 1)]
        for t in (10., 10.1, 10.2):
            out = m.update(t, [see("c", 1), see("b", 1, 80), see("b", 2, None)])
            self.assertNotIn(person, out.values())

    def test_walking_time_separates_lookalikes(self):
        def run(weight):
            m = memory(route_weight=weight)
            early = m.update(0., [see("a", 1)])[("a", "e", 1)]
            late = m.update(3.5, [see("a", 2, 1)])[("a", "e", 2)]
            m.update(10., [see("b", 1)])
            return early, late, m.update(10.1, [see("b", 1)])[("b", "e", 1)]
        early, late, answer = run(.03)
        self.assertEqual(answer, early)
        early, late, answer = run(0.)  # appearance alone cannot tell them apart
        self.assertNotIn(answer, (early, late))

    def test_two_equal_candidates_abstain(self):
        m = memory()
        known = set(m.update(0., [see("a", 1), see("a", 2)]).values())
        m.update(10., [see("b", 1)])
        self.assertNotIn(m.update(10.1, [see("b", 1)])[("b", "e", 1)], known)

    def test_entry_area_and_missed_camera_count_against_a_link(self):
        for route, options in ((Route(10., 1., 6., 14., entry_box=(0, 0, 1, 1)), dict(positions={("b", "e", 1): (5, 5)})),
                               (Route(10., 1., 6., 14., via=("mid",)), {})):
            m = memory(route, wait_score=.95)
            person = m.update(0., [see("a", 1)])[("a", "e", 1)]
            m.update(10., [see("b", 1)], **options)
            self.assertNotEqual(m.update(10.1, [see("b", 1)], **options)[("b", "e", 1)], person)
        m = memory(Route(10., 1., 6., 14., via=("mid",)), wait_score=.95)
        person = m.update(0., [see("a", 1)])[("a", "e", 1)]
        m.update(5., [], unavailable=["mid"])  # a blind camera is not evidence of absence
        m.update(10., [see("b", 1)])
        self.assertEqual(m.update(10.1, [see("b", 1)])[("b", "e", 1)], person)

    def test_original_owner_returning_splits_a_wrong_link(self):
        m = memory()
        a = m.update(0., [see("a", 1)])[("a", "e", 1)]
        m.update(10., [see("b", 1)])
        m.update(10.1, [see("b", 1)])
        out = m.update(10.2, [see("a", 1), see("b", 1)])
        self.assertEqual(out[("a", "e", 1)], a)
        self.assertNotEqual(out[("b", "e", 1)], a)
        self.assertEqual(m.events[-1]["kind"], "split")

    def test_person_followed_through_three_cameras(self):
        m = RouteMemory({("a", "b"): WALK, ("b", "c"): WALK})
        person = m.update(0., [see("a", 1)])[("a", "e", 1)]
        for t in (10., 10.1, 12.):
            m.update(t, [see("b", 1)])
        m.update(22., [see("c", 1)])
        self.assertEqual(m.update(22.1, [see("c", 1)])[("c", "e", 1)], person)

    def test_routes_are_learned_robustly_and_survive_json(self):
        rows = [("a", "b", 0., 10.+d, (d, 1.+d)) for d in (-1., -.5, 0., .5, 1.)]+[("a", "c", 0., 4.)]
        routes = fit_routes(rows)
        self.assertEqual(set(routes), {("a", "b")})  # one example is not enough for a->c
        route = routes[("a", "b")]
        self.assertEqual(route.typical_s, 10.)
        self.assertAlmostEqual(route.share, 5/6)
        self.assertEqual(route.entry_box, (-1., 0., 1., 2.))
        self.assertEqual(routes_from_json(json.loads(json.dumps(routes_to_json(routes)))), routes)
        with self.assertRaises(ValueError):
            fit_routes([("a", "b", 5., 4.)])

    def test_invalid_time_and_duplicates_are_rejected(self):
        m = memory()
        m.update(1., [see("a", 1)])
        for t, rows in ((1., []), (math.nan, []), (2., [see("a", 1), see("a", 1)])):
            with self.assertRaises(ValueError):
                m.update(t, rows)


if __name__ == "__main__":
    unittest.main()
