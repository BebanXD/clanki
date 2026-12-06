import math
import unittest

from brain import Brain, CAP_RECENTERED, CAP_SEARCH_DELAY, CAP_TURN_CLEARANCE
from robot import FakeRobot


class CapSearchTest(unittest.TestCase):
    def setUp(self):
        self.robot = FakeRobot()
        self.robot.x, self.robot.y = 3.0, 3.0
        self.robot.obstacles = []
        self.brain = Brain(self.robot, say=lambda text: None)

    def person_at(self, degrees, distance=2.0):
        angle = self.robot.th + math.radians(degrees)
        self.robot.person_pos = [self.robot.x + distance * math.cos(angle),
                                 self.robot.y + distance * math.sin(angle)]

    def test_right_exit_then_turn_in_place_and_reacquire(self):
        self.person_at(-22, distance=2.0)
        self.brain.follow()
        self.brain.tick(0)
        self.assertIsNotNone(self.robot.follow_person())
        self.assertEqual(self.robot.v, 0)
        self.assertLess(self.robot.w, 0)
        self.person_at(-55)
        self.brain.tick(CAP_SEARCH_DELAY - 0.01)
        self.assertEqual(self.brain.cmd, (0, 0))
        self.brain.tick(0.01)
        self.assertEqual(self.robot.v, 0)
        self.assertLess(self.robot.w, 0)

        for _ in range(100):
            self.robot.step(0.05)
            self.brain.tick(0.05)
            if self.robot.follow_person() is not None:
                break
        self.assertIsNotNone(self.robot.follow_person())
        self.assertEqual((self.robot.x, self.robot.y), (3.0, 3.0))
        self.assertEqual(self.robot.v, 0)
        self.assertLess(self.robot.w, 0)
        for _ in range(100):
            self.robot.step(0.05)
            self.brain.tick(0.05)
            if self.robot.v > 0:
                break
        self.assertEqual((self.robot.x, self.robot.y), (3.0, 3.0))
        self.assertLessEqual(abs(self.robot.follow_image_offset()), CAP_RECENTERED)
        self.assertGreater(self.robot.v, 0)
        self.person_at(-80)
        self.brain.tick(0.1)
        self.assertEqual(self.brain.cmd, (0, 0))  # nach der neuen Sichtung beginnt die Wartezeit erneut

    def test_edge_turn_uses_image_side_and_hysteresis(self):
        self.person_at(-7)  # Körper im Roboterkoordinatensystem leicht rechts, Kappe am linken Bildrand
        self.brain.follow()
        for offset, should_turn in ((0.51, True), (0.49, True), (0.26, True), (0.24, False), (0.49, False)):
            self.robot.follow_image_offset = lambda: offset
            self.brain.tick(0.05)
            if should_turn:
                self.assertEqual(self.robot.v, 0)
                self.assertGreater(self.robot.w, 0)
            else:
                self.assertGreater(self.robot.v, 0)
        self.person_at(80)
        self.brain.tick(CAP_SEARCH_DELAY)
        self.assertEqual(self.robot.v, 0)
        self.assertGreater(self.robot.w, 0)

    def test_edge_turn_requires_fresh_image_and_clearance_behind(self):
        self.person_at(25, distance=2.0)
        self.brain.follow()
        self.brain.tick(0)
        self.assertEqual(self.robot.v, 0)
        self.assertGreater(self.robot.w, 0)
        clear_scan = self.robot.scan()
        for scan in ([], [(a, 0) for a, _ in clear_scan],
                     [(-math.pi, CAP_TURN_CLEARANCE)] + clear_scan[1:]):
            self.robot.scan = lambda: scan
            self.brain.tick(0.05)
            self.assertEqual(self.brain.cmd, (0, 0))
        del self.robot.scan
        self.robot.follow_image_offset = lambda: None
        self.brain.tick(0.05)
        self.assertEqual(self.brain.cmd, (0, 0))
        del self.robot.follow_image_offset
        self.person_at(0, distance=1.5)
        self.brain.tick(0.05)
        self.assertEqual(self.brain.cmd, (0, 0))  # mittig am Sollabstand

    def test_entering_the_distance_band_ends_an_edge_turn(self):
        self.brain.follow()
        self.person_at(25, distance=2.0)
        self.brain.tick(.05)
        self.assertEqual(self.robot.v, 0)
        self.assertGreater(self.robot.w, 0)
        self.person_at(25, distance=1.5)
        self.brain.tick(.05)
        self.assertEqual(self.brain.cmd, (0, 0))
        self.person_at(12, distance=2.0)  # außerhalb des Bands und wieder im mittleren Bildbereich
        self.brain.tick(.05)
        self.assertGreater(self.robot.v, 0)

    def test_a_person_walking_across_the_band_does_not_move_the_base(self):
        self.brain.set_follow_settings(speed=0.20, stop_distance=1.1)
        self.brain.follow()
        for degrees in range(-30, 31):
            self.person_at(degrees, distance=1.1)
            self.brain.tick(0.05)
            self.assertIsNotNone(self.robot.follow_person())
            self.assertEqual(self.brain.cmd, (0, 0))
            self.robot.step(0.05)
        self.assertEqual(self.robot.pose(), (3.0, 3.0, 0.0))
        self.person_at(40, distance=1.1)  # aus dem Bild links, zuletzt im Ruhebereich
        self.brain.tick(CAP_SEARCH_DELAY - .01)
        self.assertEqual(self.brain.cmd, (0, 0))
        self.brain.tick(.01)
        self.assertEqual(self.robot.v, 0)
        self.assertGreater(self.robot.w, 0)

    def test_last_motion_near_center(self):
        self.person_at(3.2)
        self.brain.follow("white_cap")
        self.brain.tick(0)
        self.person_at(0.5)  # noch links der Bildmitte, aber zuletzt nach rechts gelaufen
        self.brain.tick(0.2)
        self.person_at(90)
        self.brain.tick(CAP_SEARCH_DELAY)
        self.assertEqual(self.robot.v, 0)
        self.assertLess(self.robot.w, 0)

    def test_no_first_sighting_waits_then_searches_left_until_cancelled(self):
        self.robot.person_appearance = "red_hair"
        self.brain.follow()
        self.brain.tick(50)  # Zeit vor Empfang des Auftrags zählt nicht
        self.assertEqual(self.brain.cmd, (0, 0))
        self.brain.tick(CAP_SEARCH_DELAY)
        self.assertEqual(self.robot.v, 0)
        self.assertGreater(self.robot.w, 0)
        self.brain.stop()
        self.assertEqual(self.brain.cmd, (0, 0))
        self.brain.tick(10)
        self.assertEqual(self.brain.state, "IDLE")
        self.assertEqual(self.brain.cmd, (0, 0))

    def test_camera_lidar_and_arm_interlocks(self):
        self.person_at(90)
        self.brain.follow()
        self.brain.tick(0)
        self.brain.tick(CAP_SEARCH_DELAY)
        self.assertGreater(self.robot.w, 0)
        self.robot.follow_search_ready = lambda: False  # Kamera veraltet oder Auswahl mehrdeutig
        self.brain.tick(0.05)
        self.assertEqual(self.brain.cmd, (0, 0))
        del self.robot.follow_search_ready
        clear_scan = self.robot.scan()
        for scan in ([], [(a, 0) for a, _ in clear_scan],
                     [(-math.pi, CAP_TURN_CLEARANCE)] + clear_scan[1:]):
            with self.subTest(scan=scan):
                self.robot.scan = lambda: scan
                self.brain.tick(0.05)
                self.assertEqual(self.brain.cmd, (0, 0))
        del self.robot.scan
        self.brain.tick(0.05)
        self.assertGreater(self.robot.w, 0)
        self.robot.arm = "handover"
        self.brain.tick(0.05)
        self.assertEqual(self.brain.state, "IDLE")
        self.assertEqual(self.brain.cmd, (0, 0))
