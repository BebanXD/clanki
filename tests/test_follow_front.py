import unittest
from unittest.mock import Mock, patch

import numpy as np

from brain import Brain
from real_robot import PERSON_STALE, RealRobot
from run import command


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
