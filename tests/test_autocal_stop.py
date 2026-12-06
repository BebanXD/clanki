import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import real_robot
import vision
from brain import Brain
from robot import FakeRobot


class AutocalStopTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "calib.json"
        self.profile = {"z_table_mm": -20}
        self.path.write_text(json.dumps(self.profile), encoding="utf-8")
        self.enterContext(patch.object(vision, "CALIB", str(self.path)))
        self.enterContext(patch.dict(real_robot.ARMCAL, {"auto": False, "loose": False, "msg": ""}, clear=True))
        self.enterContext(patch.object(real_robot, "AUTOCAL_STOP", threading.Event()))
        self.robot = real_robot.RealRobot.__new__(real_robot.RealRobot)
        self.robot.arm_dev = Mock()
        self.robot._arm_lock = threading.Lock()
        self.robot._handover_lock, self.robot._handover_motion = threading.Lock(), None
        self.robot._busy_until = 0
        self.robot.arm, self.robot.holding, self.robot.manual_grip = "home", None, False
        self.robot.table_raw_frame = Mock()
        self.brain = Brain(FakeRobot())
        self.brain.robot.cancel_arm_activity = self.robot.cancel_arm_activity

    def test_operator_stop_finishes_current_step_and_preserves_profile(self):
        arm = self.robot.arm_dev
        arm.move.side_effect = lambda *args, **kwargs: self.brain.stop()
        arm.settle.return_value = ((150, -150, 100), .2)
        real_robot.autocal(self.robot)
        arm.move.assert_called_once()
        arm.grip.assert_called_once_with(True)
        arm.settle.assert_called_once_with()
        arm.rest.assert_not_called()
        self.robot.table_raw_frame.assert_not_called()
        self.assertTrue(self.robot.manual_grip)
        self.assertFalse(real_robot.ARMCAL["auto"])
        self.assertIn("gestoppt", real_robot.ARMCAL["msg"])
        self.assertIsNone(real_robot.calibration_blocks(self.robot)["save"])
        self.assertEqual(self.profile, json.loads(self.path.read_bytes()))

    def test_stop_with_unconfirmed_position_requires_manual_recovery(self):
        arm = self.robot.arm_dev
        arm.grip.side_effect = lambda closed: self.brain.stop()
        arm.settle.return_value = (None, None)
        real_robot.autocal(self.robot)
        arm.move.assert_not_called()
        self.assertEqual(self.robot.arm, "blocked")
        self.assertIsNone(real_robot.calibration_blocks(self.robot)["save"])
        self.assertTrue(real_robot.calibration_blocks(self.robot)["move_point"])

    def test_next_measurement_starts_with_a_fresh_stop_signal(self):
        real_robot.AUTOCAL_STOP.set()
        with patch.object(threading, "Thread") as thread:
            real_robot.armcal_action(self.robot, "auto", {})
            thread.return_value.start.assert_called_once()
            self.assertFalse(real_robot.AUTOCAL_STOP.is_set())
            self.assertTrue(real_robot.ARMCAL["auto"])

    def test_failed_worker_start_releases_calibration_for_saving(self):
        with patch.object(threading.Thread, "start", side_effect=RuntimeError("Kein Thread verfügbar")):
            with self.assertRaises(RuntimeError):
                real_robot.armcal_action(self.robot, "auto", {})
        self.assertFalse(real_robot.ARMCAL["auto"])
        self.assertIsNone(real_robot.calibration_blocks(self.robot)["save"])
