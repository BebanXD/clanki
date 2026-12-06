import json
import tempfile
import threading
import time
import unittest
from contextlib import closing
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

from real_robot import arm_temperatures, serve
from roarm import FakeSerial, RoArm, TEMPERATURE_MAX_AGE
from robot import FakeRobot


class TemperatureSerial(FakeSerial):
    readings = [31, 32, 33, 34, 35]
    stream_first = False

    def write(self, data):
        size = super().write(data)
        if self.readings is not None and json.loads(data).get("servo_temperatures"):
            reply = json.loads(self.buf.splitlines()[-1])
            if not self.stream_first:
                self.buf = b""
            reply["servo_celsius"] = self.readings
            self.buf += json.dumps(reply).encode() + b"\n"
        return size

    @property
    def in_waiting(self):
        return len(self.buf)


class ServoTemperatureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.robot = FakeRobot()
        self.robot._arm_lock = threading.Lock()
        self.robot.arm_dev = self.arm = RoArm("memory", serial_cls=TemperatureSerial,
                                              calibration_path=Path(tmp.name) / "missing.json")

    def test_idle_probe_preserves_pose_and_handles_stream_echo_and_invalid_servo_values(self):
        self.arm.position()
        pose = self.arm.pos, self.arm._feedback_stamp
        self.arm.s.sent.clear()
        self.arm.s.stream_first = True
        self.arm.s.readings = [0, None, False, -1, 84]
        self.assertEqual(arm_temperatures(self.robot), {"state": "measured", "celsius": [0, None, None, None, 84]})
        self.assertEqual((self.arm.pos, self.arm._feedback_stamp), pose)
        self.assertEqual(arm_temperatures(self.robot)["celsius"][-1], 84)
        self.assertEqual(self.arm.s.sent, [{"T": 105, "servo_temperatures": True}])

    def test_arm_job_uses_existing_feedback_and_old_values_expire(self):
        with patch("calibration_web.LOCK", threading.Lock()) as calibration, calibration:
            self.assertEqual(arm_temperatures(self.robot)["state"], "missing")
            self.assertEqual(self.arm.s.sent, [])
        with self.robot._arm_lock:
            self.assertEqual(arm_temperatures(self.robot)["celsius"], [None] * 5)
            self.assertEqual(self.arm.s.sent, [])
            self.assertEqual(self.arm.feedback()["T"], 1051)
            self.assertEqual(arm_temperatures(self.robot)["celsius"], [31, 32, 33, 34, 35])
            with patch("roarm.time.monotonic", return_value=time.monotonic() + TEMPERATURE_MAX_AGE + 1):
                self.assertEqual(arm_temperatures(self.robot)["celsius"], [None] * 5)
        self.assertEqual(self.arm.s.sent, [{"T": 105, "servo_temperatures": True}])

    def test_stock_firmware_and_transport_failure(self):
        self.arm.s.readings = None
        self.assertEqual(arm_temperatures(self.robot), {"state": "unsupported", "celsius": [None] * 5})
        self.arm._temperature_probe_after = 0
        with patch.object(self.arm.s, "write", side_effect=OSError("Port getrennt")):
            self.assertEqual(arm_temperatures(self.robot), {"state": "missing", "celsius": [None] * 5})
        self.assertFalse(self.robot._arm_lock.locked())
        self.robot.arm_dev = None
        self.assertEqual(arm_temperatures(self.robot), {"state": "disconnected", "celsius": [None] * 5})

    def test_header_and_json_share_cpu_and_joint_measurements(self):
        server = serve(self.robot, 0, host="::1")
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with closing(HTTPConnection("::1", server.server_port, timeout=3)) as connection:
            with patch("real_robot.pi_temperature", return_value=51.3):
                connection.request("GET", "/status")
                with connection.getresponse() as reply:
                    self.assertEqual(reply.status, 200)
                    result = json.load(reply)
            self.assertEqual(result["cpu_celsius"], 51.3)
            self.assertEqual(result["arm_temperatures"]["celsius"], [31, 32, 33, 34, 35])
            for path in ("/", "/drive", "/armcal"):
                connection.request("GET", path)
                with connection.getresponse() as reply:
                    self.assertEqual(reply.status, 200)
                    page = reply.read().decode()
                self.assertLess(page.index("id=pi-temperature>"), page.index("class=arm-temperatures role=group"))
                self.assertEqual(page.count("<dd data-arm-temperature>"), 5)
                for label in ("Sockel", "S1", "S2", "Ellb.", "Griff"):
                    self.assertIn(f">{label}</dt>", page)
                self.assertNotIn("<details class=arm-temperatures>", page)
