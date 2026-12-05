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
        self.robot._busy_until = 0
        self.robot.drive = Mock()
        self.robot.scan = lambda: [(angle / 10, 5.0) for angle in range(-30, 31)]
        self.robot.route = lambda bearing, dist: bearing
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
        command(self.brain, "follow")
        self.brain.tick(0)
        frame = np.full((330, 380, 3), 38, np.uint8)
        frame[21:48, 284:327] = 220
        points = np.zeros((17, 3))
        points[:5] = [(305, 62, .9), (297, 58, .9), (313, 58, .9), (289, 62, .8), (321, 62, .8)]
        person = {"name": "person", "box": [45, 18, 335, 310], "kpts": points}
        self.robot._update_front(frame, [person], None, 10)
        self.brain.tick(0.05)
        self.assertIs(self.robot.front_person, person)
        self.assertLess(self.robot.follow_image_offset(), -.5)
        self.assertEqual(self.brain.cmd[0], 0)
        self.assertLess(self.brain.cmd[1], 0)
        clock.return_value += PERSON_STALE + .1
        self.assertIsNone(self.robot.follow_image_offset())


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
