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

    def test_head_outside_center_realigns_before_following_the_planned_route(self):
        self.brain.set_follow_settings(center_tolerance=20)
        for side in (-1, 1):
            with self.subTest(side=side):
                # Vor dem Anfahren zählt der Kopf, obwohl die Karte in die Gegenrichtung weist.
                self.robot.follow_image_offset = lambda: .30 * side
                self.slam.route = [(self.robot.x + .75, self.robot.y - .05 * side)]
                self.brain.tick(.05)
                self.assertEqual(self.robot.v, 0)
                self.assertGreater(self.robot.w * side, 0)
                self.robot.follow_image_offset = lambda: .20 * side
                self.brain.tick(.05)
                self.assertGreater(self.robot.v, 0)
                self.assertEqual(self.robot.w, 0)

    def test_delayed_camera_settles_inside_narrow_zone_at_high_speed(self):
        # 3 Bilder/s mit 0,45 s Verarbeitung: die Steuerung erhält mehrere Takte lang dasselbe Bild.
        angle = math.radians(27)
        self.robot.person_pos = [self.robot.x + 1.5 * math.cos(angle), self.robot.y + 1.5 * math.sin(angle)]
        self.brain.set_follow_settings(center_tolerance=5, speed=.30, detection_fps=3)
        camera_offset = self.robot.follow_image_offset
        self.brain.tick(0)
        received = camera_offset()
        self.robot.follow_image_offset = lambda: received
        queue = []
        next_capture = 0
        for tick in range(400):
            now = tick * .05
            if now + 1e-8 >= next_capture:
                queue.append((tick + 9, camera_offset()))
                next_capture += 1 / 3
            if queue and queue[0][0] <= tick:
                _, received = queue.pop(0)
            self.brain.tick(.05)
            self.robot.step(.05)
            self.assertEqual(self.robot.v, 0)
            if tick >= 300:
                self.assertLessEqual(abs(camera_offset()), .05)
                self.assertEqual(self.robot.w, 0)
