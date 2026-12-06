import json
import tempfile
import time
import unittest
from contextlib import closing
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import Mock, patch

from base import LEFT, RIGHT
from real_robot import serve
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


class RoArmTemperatureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.arm = RoArm("memory", serial_cls=TemperatureSerial, calibration_path=Path(tmp.name) / "missing.json")

    def test_idle_probe_preserves_pose_and_handles_stream_echo_and_invalid_servo_values(self):
        self.arm.position()
        pose = self.arm.pos, self.arm._feedback_stamp
        self.arm.s.sent.clear()
        self.arm.s.stream_first = True
        self.arm.s.readings = [0, None, False, -1, 84]
        self.assertEqual(self.arm.servo_temperatures(idle=True),
                         {"state": "measured", "celsius": [0, None, None, None, 84]})
        self.assertEqual((self.arm.pos, self.arm._feedback_stamp), pose)
        self.assertEqual(self.arm.servo_temperatures(idle=True)["celsius"][-1], 84)
        self.assertEqual(self.arm.s.sent, [{"T": 105, "servo_temperatures": True}])

    def test_arm_job_uses_existing_feedback_and_old_values_expire(self):
        self.assertEqual(self.arm.servo_temperatures(idle=False), {"state": "missing", "celsius": [None] * 5})
        self.assertEqual(self.arm.s.sent, [])
        self.assertEqual(self.arm.feedback()["T"], 1051)
        self.assertEqual(self.arm.servo_temperatures(idle=False)["celsius"], [31, 32, 33, 34, 35])
        with patch("roarm.time.monotonic", return_value=time.monotonic() + TEMPERATURE_MAX_AGE + 1):
            self.assertEqual(self.arm.servo_temperatures(idle=False)["celsius"], [None] * 5)
        self.assertEqual(self.arm.s.sent, [{"T": 105, "servo_temperatures": True}])

    def test_stock_firmware_and_transport_failure(self):
        self.arm.s.readings = None
        self.assertEqual(self.arm.servo_temperatures(idle=True), {"state": "unsupported", "celsius": [None] * 5})
        self.arm._temperature_probe_after = 0
        with patch.object(self.arm.s, "write", side_effect=OSError("Port getrennt")):
            self.assertEqual(self.arm.servo_temperatures(idle=True), {"state": "missing", "celsius": [None] * 5})


class DriveTemperatureWebTests(unittest.TestCase):
    def test_header_and_json_use_drive_and_cpu_measurements(self):
        robot = FakeRobot()
        robot.arm_dev = Mock()
        drive = Mock(moving=False)
        robot.base = drive
        server = serve(robot, 0, host="::1")
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with closing(HTTPConnection("::1", server.server_port, timeout=3)) as connection:
            with patch("real_robot.pi_temperature", return_value=51.3):
                for sample in ({"state": "ok", "celsius": [31, 32]},
                               {"state": "ok", "celsius": [None, 34]},
                               {"state": "unavailable", "celsius": [None, None]},
                               {"state": "disconnected", "celsius": [None, None]}):
                    with self.subTest(sample=sample):
                        drive.servo_temperatures.return_value = sample
                        if sample["state"] == "disconnected":
                            robot.base = None
                        connection.request("GET", "/status")
                        with connection.getresponse() as reply:
                            self.assertEqual(reply.status, 200)
                            result = json.load(reply)
                        self.assertEqual(result["cpu_celsius"], 51.3)
                        self.assertEqual(result["drive_temperatures"], sample)
                        self.assertNotIn("arm_temperatures", result)
            for path in ("/", "/drive", "/armcal"):
                connection.request("GET", path)
                with connection.getresponse() as reply:
                    self.assertEqual(reply.status, 200)
                    page = reply.read().decode()
                self.assertLess(page.index("id=pi-temperature>"), page.index("class=drive-temperatures role=group"))
                self.assertIn(">Fahrservos</span>", page)
                self.assertEqual(page.count("<dd data-drive-temperature>"), 2)
                self.assertIn(f'title="Servo {LEFT}">Links</dt>', page)
                self.assertIn(f'title="Servo {RIGHT}">Rechts</dt>', page)
                self.assertNotIn("Armservos", page)
        self.assertEqual(drive.servo_temperatures.call_count, 3)
        robot.arm_dev.servo_temperatures.assert_not_called()
