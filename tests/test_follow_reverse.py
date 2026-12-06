import math
import unittest
from unittest.mock import patch

from brain import Brain
from lidar import Lidar
from real_robot import RealRobot
from robot import FakeRobot


class FollowReverseTest(unittest.TestCase):
    def setUp(self):
        self.robot = FakeRobot()
        self.robot.x = self.robot.y = 3.0
        self.robot.obstacles = []
        self.brain = Brain(self.robot, say=lambda _: None)
        self.person_ahead(0.9)

    def person_ahead(self, distance):
        self.robot.person_pos = [self.robot.x + distance, self.robot.y]

    def test_all_target_filters_reverse_only_for_a_matching_person(self):
        for target, appearance in (("person", "plain"), ("white_cap", "white_cap"), ("red_hair", "red_hair")):
            with self.subTest(target=target):
                self.robot.person_appearance = appearance
                self.brain.follow(target)
                self.brain.tick(0.05)
                self.assertLess(self.robot.v, 0)
                self.assertEqual(self.robot.w, 0)
                if target != "person":
                    self.robot.person_appearance = "plain"
                    self.brain.tick(0.05)
                    self.assertEqual(self.brain.cmd, (0, 0))

    def test_backing_reaches_the_deadband_then_resumes_forward_following(self):
        self.person_ahead(2.4)
        self.brain.follow()
        self.brain.tick(0.1)
        self.assertGreater(self.robot.v, 0)
        self.person_ahead(0.9)
        start_x = self.robot.x
        for _ in range(600):  # bis zu 60 simulierte Sekunden
            self.brain.tick(0.1)
            if self.robot.v == 0:
                break
            self.assertLess(self.robot.v, 0)
            self.assertEqual(self.robot.w, 0)
            self.robot.step(0.1)
        self.assertLess(self.robot.x, start_x)
        distance = self.robot.follow_person()[1]
        settings = self.brain.follow_settings
        self.assertGreaterEqual(distance, settings["stop_distance"] - settings["distance_tolerance"])
        self.assertLessEqual(distance, settings["stop_distance"] + settings["distance_tolerance"])
        for _ in range(5):
            self.brain.tick(0.1)
            self.assertEqual(self.brain.cmd, (0, 0))
        self.assertEqual(getattr(self.robot, "collisions", 0), 0)
        self.robot.person_pos[0] += 0.7
        self.brain.tick(0.1)
        self.assertGreater(self.robot.v, 0)
        self.assertEqual(self.robot.w, 0)

    def test_rear_and_diagonal_obstacles_stop_an_active_reverse(self):
        self.brain.follow()
        clear_scan = self.robot.scan()
        for degrees in (-180, -135, 135):
            with self.subTest(degrees=degrees):
                self.brain.tick(0.05)
                self.assertLess(self.robot.v, 0)
                # Bei 135° liegt das Echo rund 27 cm seitlich, innerhalb der Roboterbreite.
                scan = [(angle, 0.38 if round(math.degrees(angle)) == degrees else distance)
                        for angle, distance in clear_scan]
                with patch.object(self.robot, "scan", return_value=scan):
                    self.brain.tick(0.05)
                    self.assertEqual(self.brain.cmd, (0, 0))

    def test_reverse_slows_and_stops_before_a_rear_wall(self):
        self.brain.set_follow_settings(speed=0.24, stop_distance=2.0)
        self.brain.follow()
        speeds = []
        for wall_distance in (2.0, 0.9, 0.61):
            self.robot.x = wall_distance  # Die linke Raumwand liegt direkt hinter der Basis bei x = 0.
            self.person_ahead(1.0)  # Abstand zur Zielperson bleibt konstant, allein die Wand bremst.
            self.brain.tick(0.05)
            self.assertEqual(self.robot.w, 0)
            speeds.append(-self.robot.v)
        self.assertAlmostEqual(speeds[0], 0.12)
        self.assertGreater(speeds[1], 0)
        self.assertLess(speeds[1], speeds[0])
        self.assertEqual(speeds[2], 0)

    def test_missing_rear_coverage_and_invalid_scans_stop_reverse(self):
        self.brain.follow()
        clear_scan = self.robot.scan()
        front_only = [(a, d) for a, d in clear_scan if abs(a) <= math.pi / 4]
        cases = {"leer": [], "nur vorne": front_only, "veraltet": [(a, 0.0) for a, _ in clear_scan],
                 "NaN": [(clear_scan[0][0], math.nan), *clear_scan[1:]]}
        for case, bad in cases.items():
            with self.subTest(case=case):
                self.brain.tick(0.05)
                self.assertLess(self.robot.v, 0)
                with patch.object(self.robot, "scan", return_value=bad):
                    self.brain.tick(0.05)
                    self.assertEqual(self.brain.cmd, (0, 0))

    def test_real_scan_requires_fresh_measured_rear_echoes(self):
        # Echte Scanaufbereitung und RealRobot-Adapter, ohne seriellen Port oder Kamerathread.
        sensor = Lidar.__new__(Lidar)
        sensor.count = 0
        real = RealRobot.__new__(RealRobot)
        real.lidar = sensor
        full = [(15, deg + 2.5, 2200) for deg in range(0, 360, 5)]
        front = full[:8]
        self.brain.follow()
        with patch("lidar.time.monotonic", return_value=10.0), \
                patch.object(self.robot, "scan", real.scan), patch.object(self.robot, "measured_scan", real.measured_scan):
            sensor._publish(full, 9.95)
            self.brain.tick(0.05)
            self.assertLess(self.robot.v, 0)
            for case, echoes, started in (("kein hinteres Echo", front, 9.95), ("Umlauf zu alt", full, 9.0)):
                with self.subTest(case=case):
                    sensor._publish(echoes, started)
                    self.assertTrue(all(d > 0 for _, d in real.scan()))
                    self.assertTrue(any(d == 0 for _, d in real.measured_scan()))
                    self.brain.tick(0.05)
                    self.assertEqual(self.brain.cmd, (0, 0))

    def test_near_target_at_either_image_edge_backs_straight_before_turning(self):
        self.brain.follow()
        for side in (-1, 1):
            angle = side * math.radians(25)
            self.robot.person_pos = [self.robot.x + math.cos(angle), self.robot.y + math.sin(angle)]
            self.brain.tick(0.05)
            with self.subTest(side=side):
                self.assertLess(self.robot.v, 0)
                self.assertEqual(self.robot.w, 0)
                # Bei gesperrtem Rückweg bleibt die ganze Basis stehen, obwohl der Kopf seitlich liegt.
                scan = [(a, .38 if abs(a) > math.radians(175) else d) for a, d in self.robot.scan()]
                with patch.object(self.robot, "scan", return_value=scan):
                    self.brain.tick(.05)
                    self.assertEqual(self.brain.cmd, (0, 0))

    def test_edges_of_distance_band_allow_only_head_tracking_for_all_filters(self):
        stop = 1.5
        for mode in ("person", "white_cap", "red_hair"):
            self.robot.person_appearance = mode
            self.brain.follow(mode)
            for tolerance in (0.05, 0.20, 0.50):
                self.brain.set_follow_settings(stop_distance=stop, distance_tolerance=tolerance)
                low, high = stop - tolerance, stop + tolerance
                for side in (-1, 1):
                    with self.subTest(mode=mode, tolerance=tolerance, side=side):
                        # Injizierter Sensorabstand trifft die Grenzwerte ohne Rundung der Weltkoordinaten.
                        bearing = side * math.radians(25)
                        for distance in (high + .001, high, stop, low, low - .001, low):
                            with patch.object(self.robot, "follow_person", return_value=(bearing, distance)):
                                self.brain.tick(0.05)
                            if distance < low:
                                self.assertLess(self.robot.v, 0)
                                self.assertEqual(self.robot.w, 0)
                            else:
                                self.assertEqual(self.robot.v, 0)
                                self.assertGreater(side * self.robot.w, 0)

    def test_changing_tolerance_live_stops_and_resumes_both_directions(self):
        self.brain.follow()
        for direction in (-1, 1):
            with self.subTest(direction=direction):
                self.person_ahead(2.0 + direction * .35)
                self.brain.set_follow_settings(stop_distance=2.0, distance_tolerance=.05, speed=.15)
                self.brain.tick(.05)
                self.assertGreater(direction * self.robot.v, 0)
                self.brain.set_follow_settings(distance_tolerance=.50)
                self.brain.tick(.05)
                self.assertEqual(self.brain.cmd, (0, 0))
                self.brain.set_follow_settings(speed=.05)
                self.brain.tick(.05)
                self.assertEqual(self.brain.cmd, (0, 0))
                self.brain.set_follow_settings(distance_tolerance=.20)
                self.brain.tick(.05)
                self.assertGreater(direction * self.robot.v, 0)
                self.assertLessEqual(abs(self.robot.v), .05)
                self.assertEqual(self.brain.state, "FOLLOW")

    def test_lost_target_and_stop_override_a_clear_reverse_path(self):
        self.brain.follow()
        self.brain.tick(0.05)
        self.assertLess(self.robot.v, 0)
        self.robot.person_pos = [self.robot.x, self.robot.y + 1]
        self.brain.tick(0.05)
        self.assertEqual(self.brain.cmd, (0, 0))
        self.person_ahead(0.9)
        self.brain.tick(0.05)
        self.assertLess(self.robot.v, 0)
        self.brain.stop()
        self.assertEqual((self.robot.v, self.robot.w), (0, 0))
        self.brain.tick(0.05)
        self.assertEqual(self.brain.state, "IDLE")
        self.assertEqual(self.brain.cmd, (0, 0))

    def test_live_speed_and_distance_sliders_apply_in_reverse(self):
        self.brain.follow()
        self.brain.set_follow_settings(speed=0.05, stop_distance=2.0)
        self.brain.tick(0.05)
        slow = -self.robot.v
        self.assertGreater(slow, 0)
        self.assertLessEqual(slow, 0.05)
        self.brain.set_follow_settings(speed=0.30)
        self.brain.tick(0.05)
        self.assertGreater(-self.robot.v, slow)
        self.assertLessEqual(-self.robot.v, 0.30)
        self.brain.set_follow_settings(stop_distance=0.9)
        for distance in (0.9, 0.85, 0.95):
            self.person_ahead(distance)
            self.brain.tick(0.05)
            self.assertEqual(self.brain.cmd, (0, 0))
        self.brain.set_follow_settings(stop_distance=0.6)
        self.brain.tick(0.05)
        self.assertGreater(self.robot.v, 0)

    def test_nearby_come_backs_up_to_its_band_while_bring_still_approaches(self):
        self.person_ahead(1.2)
        self.brain.set_follow_settings(stop_distance=2.0)
        self.brain.come()
        self.brain.tick(.05)
        self.assertLess(self.robot.v, 0)
        self.assertEqual(self.robot.w, 0)
        with patch.object(self.robot, "measured_scan", return_value=[]):
            self.brain.tick(.05)
            self.assertEqual(self.brain.cmd, (0, 0))
            self.assertEqual(self.brain.state, "DRIVE")
        for _ in range(500):
            self.brain.tick(.1)
            self.robot.step(.1)
            if self.brain.state == "IDLE":
                break
        self.assertEqual(self.brain.state, "IDLE")
        self.assertGreaterEqual(self.robot.person()[1], 1.8)
        self.assertLessEqual(self.robot.person()[1], 2.2)
        self.assertEqual(self.brain.cmd, (0, 0))
        self.person_ahead(1.2)
        self.brain.bring("pliers")
        self.brain.tick(.05)
        self.assertEqual(self.brain.state, "DRIVE")
        self.assertGreater(self.robot.v, 0)
