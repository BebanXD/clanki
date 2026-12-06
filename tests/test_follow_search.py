import math
import unittest
from unittest.mock import patch

from brain import Brain, CAP_SEARCH_DELAY, CAP_TURN_CLEARANCE, FACE_REACTION_TIMES, LINES
from robot import FakeRobot


class CapSearchTest(unittest.TestCase):
    def setUp(self):
        self.robot = FakeRobot()
        self.robot.x, self.robot.y = 3.0, 3.0
        self.robot.obstacles = []
        self.now = 0.0
        self.said = []
        self.brain = Brain(self.robot, say=self.said.append, clock=lambda: self.now)

    def tick(self, dt):
        self.now += dt
        self.brain.tick(dt)

    def person_at(self, degrees, distance=2.0):
        angle = self.robot.th + math.radians(degrees)
        self.robot.person_pos = [self.robot.x + distance * math.cos(angle),
                                 self.robot.y + distance * math.sin(angle)]

    def test_follow_celebrates_each_completed_search_once(self):
        self.person_at(0)
        self.brain.follow()
        self.tick(0)
        self.assertEqual(self.brain.face, "forward")
        self.person_at(90)
        self.tick(0.5)
        self.person_at(0)
        self.tick(0.05)
        self.assertEqual(self.brain.face, "forward")

        for _ in range(2):
            self.person_at(90)
            self.tick(CAP_SEARCH_DELAY)
            self.assertEqual(self.brain.face, "searching")
            self.person_at(0)
            self.tick(0.05)
            self.assertEqual(self.brain.face, "happy")
            self.assertGreater(self.robot.v, 0)
            self.tick(FACE_REACTION_TIMES["happy"] - 0.1)
            self.assertEqual(self.brain.face, "happy")
            self.tick(0.2)
            self.assertEqual(self.brain.face, "forward")

    def test_stationary_search_waits_for_confirmed_target_and_valid_scan(self):
        self.person_at(90)
        self.brain.set_follow_settings(search_angle=0)
        self.brain.follow()
        self.tick(0)
        self.tick(CAP_SEARCH_DELAY + 5)
        self.assertEqual(self.brain.cmd, (0, 0))
        self.person_at(0)
        self.robot.person_appearance = "red_hair"  # falsches Ziel
        self.tick(0.05)
        self.assertNotEqual(self.brain.face, "happy")
        self.robot.person_appearance = "white_cap"
        self.robot.scan = lambda: []
        self.tick(0.05)
        self.assertNotEqual(self.brain.face, "happy")
        del self.robot.scan
        self.tick(0.05)
        self.assertEqual(self.brain.face, "happy")
        self.brain.stop()
        self.assertEqual(self.brain.face, "stopped")

    def test_follow_waiting_for_usable_camera_frames_does_not_count_as_search(self):
        self.person_at(90)
        self.robot.follow_search_ready = lambda: False  # Kamera liefert nur veraltete oder mehrdeutige Bilder
        self.brain.follow()
        self.tick(0)
        self.tick(CAP_SEARCH_DELAY + 5)
        self.assertEqual(self.brain.cmd, (0, 0))
        del self.robot.follow_search_ready
        self.person_at(0)
        self.tick(0.05)
        self.assertEqual(self.brain.face, "forward")

    def test_nearby_recipient_found_after_search_keeps_happy_on_arrival(self):
        self.person_at(90)
        self.brain.come()
        self.tick(0)
        self.tick(CAP_SEARCH_DELAY)
        self.person_at(0, distance=self.brain.follow_settings["stop_distance"])
        self.tick(0.05)
        self.assertEqual(self.brain.state, "IDLE")
        self.assertEqual(self.brain.cmd, (0, 0))
        self.assertEqual(self.brain.face, "happy")
        self.assertIn(self.said[-1], LINES["here"])
        self.tick(FACE_REACTION_TIMES["happy"] + 0.1)
        self.assertEqual(self.brain.face, "idle")

    def test_delivery_recipient_found_then_lost_again(self):
        self.person_at(90)
        self.brain.bring("pliers")
        self.tick(0)
        self.tick(CAP_SEARCH_DELAY)
        self.person_at(0)
        self.tick(0.05)
        self.assertEqual(self.brain.face, "happy")
        self.person_at(90)
        self.tick(0.5)
        self.assertEqual(self.brain.face, "worried")
        self.person_at(0)
        self.tick(0.05)
        self.assertEqual(self.brain.face, "forward")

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
        self.assertLessEqual(abs(self.robot.follow_image_offset()), self.brain.follow_settings["center_tolerance"] / 100)
        self.assertGreater(self.robot.v, 0)
        self.person_at(-80)
        self.brain.tick(0.1)
        self.assertEqual(self.brain.cmd, (0, 0))  # nach der neuen Sichtung beginnt die Wartezeit erneut

    def test_head_crosses_both_edges_of_the_center_band_without_a_latch(self):
        self.person_at(-2)  # Körper leicht rechts, für die Drehung zählt die Bildposition des Kopfes.
        self.brain.set_follow_settings(center_tolerance=20)
        self.brain.follow()
        for offset in (-.201, -.20, -.199, 0, .199, .20, .201, .20, .201):
            with self.subTest(offset=offset), patch.object(self.robot, "follow_image_offset", return_value=offset):
                self.brain.tick(.05)
                if abs(offset) > .20:
                    self.assertEqual(self.robot.v, 0)
                    self.assertGreater(self.robot.w * offset, 0)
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

    def test_head_turn_in_the_distance_band_scales_with_offset_for_all_filters(self):
        self.person_at(0, distance=1.5)
        self.brain.set_follow_settings(center_tolerance=20)
        for target in ("white_cap", "person", "red_hair"):
            self.robot.person_appearance = target
            self.brain.follow(target)
            for side in (-1, 1):
                with self.subTest(target=target, side=side):
                    rates = []
                    for magnitude in (.20, .22, .45, .80, .20):
                        with patch.object(self.robot, "follow_image_offset", return_value=side * magnitude):
                            self.brain.tick(.05)
                        self.assertEqual(self.robot.v, 0)
                        rates.append(side * self.robot.w)
                    self.assertEqual((rates[0], rates[-1]), (0, 0))
                    self.assertTrue(0 < rates[1] < rates[2] < rates[3], rates)

    def test_adjusting_center_tolerance_takes_effect_on_the_next_tick(self):
        self.person_at(0, distance=1.5)
        self.brain.follow()
        with patch.object(self.robot, "follow_image_offset", return_value=.25):
            for tolerance in (20, 25, 30, 20):
                with self.subTest(tolerance=tolerance):
                    self.brain.set_follow_settings(center_tolerance=tolerance)
                    self.brain.tick(.05)
                    self.assertEqual(self.robot.v, 0)
                    if tolerance < 25:
                        self.assertGreater(self.robot.w, 0)
                    else:
                        self.assertEqual(self.robot.w, 0)

    def test_follow_turns_to_a_person_at_the_right_distance_then_holds(self):
        self.brain.set_follow_settings(stop_distance=1.1, center_tolerance=20)
        self.person_at(25, distance=1.1)
        self.brain.follow()
        self.brain.tick(.05)
        self.assertGreater(self.robot.w, 0)
        for _ in range(120):
            self.assertEqual(self.robot.v, 0)
            self.robot.step(.05)
            self.brain.tick(.05)
            if self.robot.w == 0:
                break
        self.assertEqual(self.brain.cmd, (0, 0))
        self.assertLessEqual(abs(self.robot.follow_image_offset()), .20)
        self.assertEqual((self.robot.x, self.robot.y), (3.0, 3.0))
        self.assertGreater(self.robot.th, 0)
        self.person_at(24, distance=1.1)
        self.brain.tick(.05)
        self.person_at(40, distance=1.1)  # zuletzt am linken Bildrand gesehen
        self.brain.tick(CAP_SEARCH_DELAY - .01)
        self.assertEqual(self.brain.cmd, (0, 0))
        self.brain.tick(.01)
        self.assertEqual(self.robot.v, 0)
        self.assertGreater(self.robot.w, 0)

    def test_in_place_turn_stops_with_unsafe_clearance_stale_or_ambiguous_frames(self):
        self.person_at(25, distance=1.5)
        self.brain.follow()
        self.brain.tick(.05)
        self.assertGreater(self.robot.w, 0)
        clear = self.robot.scan()
        blocked = [(a, CAP_TURN_CLEARANCE if a == clear[0][0] else d) for a, d in clear]
        with patch.object(self.robot, "scan", return_value=blocked):
            self.brain.tick(.05)
            self.assertEqual(self.brain.cmd, (0, 0))
        for ambiguous in (False, True):
            with self.subTest(ambiguous=ambiguous):
                self.brain.tick(.05)
                self.assertGreater(self.robot.w, 0)
                # Der Kameraadapter gibt nur bei einer frischen eindeutigen Sichtung ein Ziel aus.
                with patch.object(self.robot, "follow_person", return_value=None), \
                        patch.object(self.robot, "follow_image_offset", return_value=None), \
                        patch.object(self.robot, "follow_ambiguous", return_value=ambiguous), \
                        patch.object(self.robot, "follow_search_ready", return_value=False):
                    self.brain.tick(.05)
                    self.assertEqual(self.brain.cmd, (0, 0))
                    self.brain.tick(CAP_SEARCH_DELAY)
                    self.assertEqual(self.brain.cmd, (0, 0))
        self.brain.tick(.05)
        self.assertGreater(self.robot.w, 0)
        self.brain.stop()
        self.assertEqual(self.brain.cmd, (0, 0))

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
