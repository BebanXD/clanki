import math
import unittest

from brain import Brain, SEARCH_W, V_MAX
from robot import FakeRobot


class SteeringTest(unittest.TestCase):
    def setUp(self):
        self.brain = Brain(FakeRobot())

    def test_equal_bearing_errors_keep_scan_order(self):
        for first in (0.2, -0.2):
            with self.subTest(first=first):
                scan = [(0.8, 4.0), (first, 4.0), (-first, 4.0)]
                v, w = self.brain._steer(0.0, 3.0, scan)
                self.assertAlmostEqual(w, 1.5 * first)
                self.assertAlmostEqual(v, V_MAX * math.cos(first))

    def test_adjacent_echo_blocks_an_apparently_clear_ray(self):
        # Rechter Rand des Hindernisses: 75 cm voraus, 20 cm neben der Mittellinie.
        obstacle = (math.atan2(-0.20, 0.75), math.hypot(0.75, 0.20))
        blocked = [(0.0, 4.0), obstacle]
        self.assertEqual(self.brain._steer(0.0, 3.0, blocked), (0.0, SEARCH_W))
        escape = math.pi / 4
        _, w = self.brain._steer(0.0, 3.0, blocked + [(escape, 4.0)])
        self.assertAlmostEqual(w, 1.5 * escape)

    def test_forward_speed_uses_nearest_clearance_while_turning(self):
        heading = math.pi / 4
        cases = [
            ("frei", [], V_MAX),
            # Das zweite Echo bei 95 cm liegt genau auf halber Bremsstrecke (40 bis 150 cm).
            ("bremsen", [(math.radians(10), 1.35), (0.0, 0.95)], V_MAX / 2),
            # 45 cm bei -60°: 22,5 cm voraus, 39 cm seitlich. Die freie Linksdrehung bleibt möglich.
            ("anhalten", [(math.radians(-60), 0.45)], 0.0),
        ]
        for case, obstacles, speed in cases:
            with self.subTest(case=case):
                v, w = self.brain._steer(heading, 3.0, [(heading, 4.0)] + obstacles)
                self.assertAlmostEqual(w, 1.5 * heading)
                self.assertAlmostEqual(v, speed * math.cos(heading))
