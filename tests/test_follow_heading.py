import math
import unittest

import numpy as np

from brain import Brain
from lidar import to_bins
from real_robot import RealRobot
from robot import FakeRobot
from slam import Slam


class FollowHeadingTest(unittest.TestCase):
    def setUp(self):
        self.robot = FakeRobot()
        self.robot.x = self.robot.y = 3.0
        self.robot.person_pos = [5.4, 3.0]
        self.returns = [(15, deg + 2.5, 4000) for deg in range(0, 360, 5)]
        self.robot.scan = lambda: to_bins(self.returns)
        # Der echte Routenadapter übernimmt die Richtung des ersten vorausliegenden SLAM-Wegpunkts.
        adapter = RealRobot.__new__(RealRobot)
        self.slam = adapter.slam = Slam()
        self.slam.pose = self.robot.pose()
        self.robot.route = adapter.route
        self.brain = Brain(self.robot, say=lambda _: None)
        self.brain.follow()

    def test_centered_target_drives_straight_between_hardware_scan_rays(self):
        self.assertNotIn(0, [a for a, _ in self.robot.scan()])
        for dy in (0, -.03, .03):
            with self.subTest(dy=dy):
                self.robot.person_pos[1] = self.robot.y + dy
                self.slam.plan(self.robot.person_pos)
                self.assertLessEqual(abs(self.slam.heading()), math.radians(5))
                self.brain.tick(.05)
                self.assertGreater(self.robot.v, 0)
                self.assertEqual(self.robot.w, 0)

    def test_real_detour_keeps_its_turn_for_centered_target(self):
        # Die Karte kennt eine Wand vor dem Ziel, der aktuelle LiDAR-Umlauf zeigt freien Raum.
        (x1, y1), (x2, y2) = self.slam.cells(np.array([[4.0, 2.4], [4.05, 3.55]]))
        self.slam.logodds[y1:y2 + 1, x1:x2 + 1] = 4.0
        self.slam.plan(self.robot.person_pos)
        heading = self.slam.heading()
        self.assertGreater(abs(heading), math.radians(5))
        self.brain.tick(.05)
        self.assertGreater(self.robot.w * heading, 0)

    def test_adjacent_hardware_echo_blocks_the_straight_corridor(self):
        self.slam.plan(self.robot.person_pos)
        # Jedes Echo liegt neben der Mittellinie, aber noch innerhalb der Roboterbreite.
        for angle, away in ((12.5, 1), (347.5, -1)):
            with self.subTest(angle=angle):
                self.returns.append((15, angle, 1000))
                self.brain.tick(.05)
                self.assertGreater(self.robot.w * away, 0)
                self.returns.pop()

    def test_head_outside_center_keeps_steering(self):
        for side in (-1, 1):
            with self.subTest(side=side):
                # Kopf außerhalb der Bildmitte und nur ein kleiner Kurswechsel geplant.
                self.robot.follow_image_offset = lambda: .30 * side
                self.slam.route = [(self.robot.x + .75, self.robot.y + .05 * side)]
                self.brain.tick(.05)
                self.assertGreater(self.robot.v, 0)
                self.assertGreater(self.robot.w * side, 0)
