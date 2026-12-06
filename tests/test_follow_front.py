import math
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from brain import Brain
from real_robot import PERSON_STALE, RealRobot
from run import command
from vision import CAP_BOX_GAP, CAP_CONFIRM_AGE, CAP_PERSON_CONF, PERSON_CONF, Vision, WhiteCapTracker


class FrontCameraFollowTest(unittest.TestCase):
    def setUp(self):
        # Echte Auswahl, Distanzfusion und Ablaufsteuerung; nur Sensoren und Räder ersetzen.
        self.robot = RealRobot.__new__(RealRobot)
        self.robot.arm = "home"
        self.robot.vision_mode = "auto"
        self.robot._vision_lock = threading.Lock()
        self.robot._handover_lock, self.robot._handover_motion = threading.Lock(), None
        self.robot._front_seen_at = 0.0
        self.robot._busy_until = 0
        self.robot.drive = Mock()
        self.robot.scan = lambda: [(angle / 10, 5.0) for angle in range(-30, 31)]
        self.robot.route = lambda bearing, dist: bearing
        self.robot.pose = lambda: (0.0, 0.0, 0.0)
        self.brain = Brain(self.robot, say=lambda text: None)
        self.frame = np.full((330, 380, 3), 38, np.uint8)
        self.left = {"name": "person", "box": [35, 18, 175, 215]}
        self.right = {"name": "person", "box": [200, 30, 320, 190]}
        self.frame[22:51, 79:131] = (45, 93, 164)
        self.frame[33:55, 236:284] = 220

    def observe(self, stamp):
        self.robot._update_front(self.frame, [self.left, self.right], None, stamp)
        self.brain.tick(0.05)

    @patch("real_robot.time.monotonic")
    def test_change_target_and_stop_on_ambiguity_or_loss(self, clock):
        self.brain.set_follow_settings(stop_distance=1.0)  # Testpersonen außerhalb des Ruhebereichs
        clock.return_value = 10
        command(self.brain, "follow red_hair")
        self.brain.tick(0.05)
        self.observe(10)
        self.assertIs(self.robot.front_person, self.left)
        self.assertGreater(self.brain.cmd[1], 0)

        clock.return_value = 11
        command(self.brain, "follow white_cap")
        self.brain.tick(0.05)
        self.observe(10.9)  # ein noch in der Erkennung befindliches Bild des alten Auftrags
        self.assertEqual(self.brain.cmd, (0, 0))
        self.observe(11)
        self.assertIs(self.robot.front_person, self.right)
        self.assertLess(self.brain.cmd[1], 0)

        self.frame[22:51, 79:131] = 220
        self.observe(11)
        self.assertIsNone(self.robot.front_person)
        self.assertEqual(self.brain.cmd, (0, 0))
        self.frame[:] = 38
        self.observe(11)
        self.assertEqual(self.brain.cmd, (0, 0))

        self.frame[33:55, 236:284] = 220
        self.observe(11)
        self.assertEqual(self.brain.cmd[0], 0)
        self.assertLess(self.brain.cmd[1], 0)
        # Nach der Drehung ist dieselbe Kappe mittig im Bild; jetzt fährt die Basis wieder vor.
        self.frame[:] = 38
        self.frame[33:55, 166:214] = 220
        centered = dict(self.right, box=[130, 30, 250, 190])
        self.robot._update_front(self.frame, [centered], None, 11)
        self.brain.tick(.05)
        self.assertGreater(self.brain.cmd[0], 0)
        clock.return_value += PERSON_STALE + 0.1  # Kamera liefert kein neues Bild
        self.brain.tick(0.05)
        self.assertEqual(self.brain.cmd, (0, 0))
        command(self.brain, "stop")
        self.brain.tick(0.05)
        self.observe(clock.return_value)
        self.assertIs(self.robot.front_person, self.left)  # normale Auswahl: die nähere Person
        self.assertIsNone(self.robot.follow_person())
        self.assertEqual(self.brain.cmd, (0, 0))

    @patch("real_robot.time.monotonic")
    def test_search_distinguishes_empty_ambiguous_stale_and_switched_frames(self, clock):
        clock.return_value = 10
        command(self.brain, "follow")
        self.brain.tick(0)
        self.assertFalse(self.robot.follow_search_ready())
        self.frame[22:51, 79:131] = 220
        self.observe(10)
        self.assertFalse(self.robot.follow_search_ready())  # zwei weiße Kappen
        self.frame[:] = 38
        self.observe(10)
        self.assertTrue(self.robot.follow_search_ready())
        clock.return_value += PERSON_STALE + 0.1
        self.assertFalse(self.robot.follow_search_ready())
        command(self.brain, "follow")
        self.brain.tick(0)
        self.observe(10)
        self.assertFalse(self.robot.follow_search_ready())

    @patch("real_robot.time.monotonic", return_value=10)
    def test_follow_uses_the_visible_head_side_when_the_body_box_is_centered(self, clock):
        self.brain.set_follow_settings(stop_distance=0.6)  # außerhalb des Rückfahrbereichs nachführen
        frame = np.full((330, 380, 3), 38, np.uint8)
        points = np.zeros((17, 3))
        points[:5] = [(305, 62, .9), (297, 58, .9), (313, 58, .9), (289, 62, .8), (321, 62, .8)]
        person = {"name": "person", "box": [45, 18, 335, 310], "kpts": points}
        for appearance, color in (("white_cap", (220, 220, 220)), ("red_hair", (45, 93, 164))):
            with self.subTest(appearance=appearance):
                command(self.brain, f"follow {appearance}")
                self.brain.tick(0)
                frame[21:48, 284:327] = color
                self.robot._update_front(frame, [person], None, clock.return_value)
                self.brain.tick(0.05)
                self.assertIs(self.robot.front_person, person)
                self.assertLess(self.robot.follow_image_offset(), -.5)
                self.assertEqual(self.brain.cmd[0], 0)
                self.assertLess(self.brain.cmd[1], 0)
                clock.return_value += PERSON_STALE + .1
                self.assertIsNone(self.robot.follow_image_offset())

    @patch("real_robot.time.monotonic", return_value=10)
    def test_order_refuses_a_person_across_the_frame_even_if_clothing_matches(self, clock):
        self.robot.set_follow_appearance("person", lock_target=True)
        self.robot._update_front(self.frame, [self.left], None, 10)
        self.assertIsNotNone(self.robot.follow_person())
        self.robot._update_front(self.frame, [], None, 10.1)
        self.assertTrue(self.robot.follow_search_ready())
        self.robot._update_front(self.frame, [self.right], None, 10.2)
        self.assertTrue(self.robot.follow_ambiguous())
        self.assertIsNone(self.robot.follow_person())
        # Auch eine weitere Aufnahme darf die Mehrdeutigkeit vor dem nächsten Regeltakt nicht löschen.
        self.robot._update_front(self.frame, [self.left], None, 10.3)
        self.assertIsNone(self.robot.follow_person())

    @patch("real_robot.time.monotonic", return_value=10)
    def test_disjoint_lookalike_within_handover_distance(self, clock):
        frame = np.full((240, 320, 3), 54, np.uint8)
        self.robot.scan = lambda: [(angle / 10, .70) for angle in range(-30, 31)]
        for box_a, box_b in (([94, 1, 136, 239], [184, 1, 226, 239]),
                             ([15, 20, 65, 215], [105, 20, 155, 215])):
            with self.subTest(replacement=box_b):
                self.robot.set_follow_appearance("person", lock_target=True)
                self.robot._update_front(frame, [{"name": "person", "box": box_a}], None, clock.return_value)
                self.assertTrue(self.robot._recipient_ready(self.robot._follow_mode))
                clock.return_value += .2
                self.robot._update_front(frame, [], None, clock.return_value)
                clock.return_value += .2
                self.robot._update_front(frame, [{"name": "person", "box": box_b}], None, clock.return_value)
                self.assertTrue(self.robot.follow_ambiguous())
                self.assertFalse(self.robot._recipient_ready(self.robot._follow_mode))

    @patch("real_robot.time.monotonic", return_value=10)
    def test_expired_lidar_blocks_handover_even_while_camera_frame_is_fresh(self, clock):
        frame = np.full((240, 320, 3), 54, np.uint8)
        person = {"name": "person", "box": [100, 0, 180, 238]}
        self.robot.scan = lambda: [(angle / 10, .7) for angle in range(-30, 31)]
        self.robot.set_follow_appearance("person", lock_target=True)
        self.robot._update_front(frame, [person], None, 10)
        self.assertTrue(self.robot._recipient_ready(self.robot._follow_mode))
        self.robot.scan = lambda: [(angle / 10, 0) for angle in range(-30, 31)]
        self.assertFalse(self.robot._recipient_ready(self.robot._follow_mode))
        clock.return_value += .4
        self.robot._update_front(frame, [person], None, clock.return_value)
        self.assertFalse(self.robot._recipient_ready(self.robot._follow_mode))

    @patch("real_robot.time.monotonic", return_value=10)
    def test_order_accepts_matching_person_after_turn_but_rejects_different_shirt(self, clock):
        self.robot.set_follow_appearance("person", lock_target=True)
        first = {"name": "person", "box": [200, 30, 320, 190]}
        centered = {"name": "person", "box": [130, 30, 250, 190]}
        shirt = (180, 90, 50)
        self.frame[78:112, 238:282] = shirt
        self.robot._update_front(self.frame, [first], None, 10)
        self.robot._update_front(self.frame, [], None, 10.1)
        # Kamera dreht nach rechts. Dieselbe Person steht jetzt mittig im Bild.
        self.robot.pose = lambda: (0.0, 0.0, -math.radians(13))
        self.frame[:] = 38
        self.frame[78:112, 168:212] = shirt
        clock.return_value += 3.2
        self.robot._update_front(self.frame, [centered], None, clock.return_value)
        self.assertIsNotNone(self.robot.follow_person())
        self.frame[78:112, 168:212] = (20, 200, 210)
        self.robot._update_front(self.frame, [centered], None, clock.return_value)
        self.assertTrue(self.robot.follow_ambiguous())
        self.assertIsNone(self.robot.follow_person())

    @patch("real_robot.time.monotonic", return_value=10)
    def test_order_requires_one_person_matching_the_filter_and_rechecks_before_handover(self, clock):
        self.robot.set_follow_appearance("person", lock_target=True)
        self.robot._update_front(self.frame, [self.left, self.right], None, 10)
        self.assertTrue(self.robot.follow_ambiguous())
        self.robot.set_follow_appearance("white_cap", lock_target=True)
        self.robot.scan = lambda: [(angle / 10, .7) for angle in range(-30, 31)]
        close = dict(self.right, box=[200, 30, 320, 330])
        self.frame[33:64, 234:286] = 220
        self.robot._update_front(self.frame, [self.left, close], None, 10)
        self.assertIs(self.robot.front_person, close)
        self.robot._arm_job = Mock()
        self.robot.arm_dev = Mock()
        self.robot.holding, self.robot.arm = "pliers", "holding"
        self.robot.arm_handover()
        self.robot._arm_job.assert_called_once()
        deferred_move = self.robot._arm_job.call_args.args[0]
        self.robot.arm_release(require_recipient=True)
        deferred_release = self.robot._arm_job.call_args.args[0]
        self.assertIsNot(deferred_move, deferred_release)
        self.robot._update_front(self.frame, [], None, 10)
        self.robot.hand_target = lambda: (250, 10, 100)
        arm = Mock()
        deferred_move(arm)
        deferred_release(arm)
        arm.move.assert_not_called()
        arm.handover.assert_not_called()
        arm.release.assert_not_called()
        self.assertEqual(self.robot.holding, "pliers")
        self.assertEqual(self.robot.arm, "holding")


class CapContinuityTest(unittest.TestCase):
    @patch("follow_appearance.white_cap_evidence", side_effect=lambda frame, det: det["evidence"])
    def test_faint_cap_stays_on_the_same_moving_box_between_strong_sightings(self, score):
        tracker = WhiteCapTracker()
        for i in range(31):  # 6 s mit sicherem Farbtreffer nur alle 3 s, dazwischen verschattete Kappe
            person = {"name": "person", "box": [10 + i, 4, 50 + i, 84], "evidence": 1 if i % 15 else 2}
            stranger = {"name": "person", "box": [150, 4, 200, 120], "evidence": 1}
            seen, ambiguous = tracker.choose(None, [stranger, person], i / 5)
            self.assertIs(seen, person)
            self.assertFalse(ambiguous)
        self.assertEqual(score.call_count, 62)  # jede Box einmal je Bild
        self.assertEqual(tracker.choose(None, [stranger], 6.2), (None, False))
        self.assertEqual(tracker.choose(None, [], 6.4), (None, False))
        person["evidence"] = 1
        self.assertEqual(tracker.choose(None, [person], 6 + CAP_BOX_GAP + 0.1), (None, False))

    @patch("follow_appearance.white_cap_evidence", side_effect=lambda frame, det: det["evidence"])
    def test_weak_evidence_needs_confirmation_and_unambiguous_continuity(self, score):
        tracker = WhiteCapTracker()
        person = {"name": "person", "box": [10, 4, 50, 84], "evidence": 1}
        self.assertEqual(tracker.choose(None, [person], 0), (None, False))
        person["evidence"] = 2
        tracker.choose(None, [person], 0)
        person["evidence"] = 1
        for i in range(1, int(CAP_CONFIRM_AGE * 5) + 1):
            self.assertIs(tracker.choose(None, [person], i / 5)[0], person)
        self.assertEqual(tracker.choose(None, [person], CAP_CONFIRM_AGE + 0.1), (None, False))
        person["evidence"] = 2
        tracker.choose(None, [person], 10)
        person["evidence"] = 1
        crossing = dict(person, box=[12, 4, 53, 84])
        self.assertEqual(tracker.choose(None, [person, crossing], 10.2), (None, True))
        self.assertEqual(tracker.choose(None, [crossing], 10.4), (None, False))
        person["evidence"] = 2
        tracker.choose(None, [person], 11)
        person["evidence"] = 1
        newcomer = {"name": "person", "box": [100, 4, 140, 84], "evidence": 2}
        self.assertEqual(tracker.choose(None, [person, newcomer], 11.2), (None, True))

    def test_front_detector_can_pass_weak_person_boxes_only_in_cap_mode(self):
        camera = Vision.__new__(Vision)
        camera.tool_finder = None
        box = [10, 4, 50, 84]
        confidence = (CAP_PERSON_CONF + PERSON_CONF) / 2
        camera.person_detector = lambda frame, threshold: [(confidence, box, None)] if confidence >= threshold else []
        self.assertEqual(camera.detect(None), [])
        self.assertEqual(camera.detect(None, person_conf=CAP_PERSON_CONF)[0]["box"], box)
