import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from brain import Brain, FACE_SLEEP_AFTER
from real_robot import RealRobot, serve
from roarm import FakeSerial, RoArm


class ArmLightWebTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.arm = RoArm("sim", serial_cls=FakeSerial, calibration_path=Path(directory) / "calib.json")
        self.robot = RealRobot.__new__(RealRobot)
        self.robot.arm_dev = self.arm
        self.robot.arm = "home"
        self.robot.table_watchers = 0
        self.now = 0.0
        self.brain = Brain(self.robot, clock=lambda: self.now)
        server = serve(self.robot, 0, host="::1", brain=self.brain)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.url = f"http://[::1]:{server.server_port}/arm/light"
        self.opener = build_opener(ProxyHandler({}))

    def request(self, data=None):
        req = Request(self.url, data=data, headers={"Content-Type": "application/json"})
        try:
            response = self.opener.open(req, timeout=5)
        except HTTPError as exc:
            response = exc
        with response:
            return response.status, json.load(response)

    def test_drive_page_shows_arm_light_alongside_existing_controls(self):
        with self.opener.open(self.url.removesuffix("/arm/light") + "/drive", timeout=5) as response:
            page = response.read().decode("utf-8")
        for control in ('id="arm-light"', 'data-light=on', 'data-light=off', 'id=operator-grip',
                        'id=operator-torque', 'id="speed"', 'id=grasp-order'):
            with self.subTest(control=control):
                self.assertIn(control, page)
        self.assertNotIn('data-cmd="table ', page)
        self.assertEqual(self.arm.s.sent, [])

    def test_panel_and_operator_share_the_last_command(self):
        self.assertEqual(self.request(), (200, {"available": True, "enabled": None}))
        self.assertEqual(self.request(b'{"enabled":true}'), (200, {"available": True, "enabled": True}))
        self.robot.set_arm_light(False)
        self.assertEqual(self.request(), (200, {"available": True, "enabled": False}))
        self.assertEqual(self.arm.s.sent, [{"T": 114, "led": 255}, {"T": 114, "led": 0}])

    def test_invalid_requests_never_reach_the_serial_port(self):
        for data in (b"", b"{", b"[]", b"{}", b'{"enabled":1}', b'{"enabled":"false"}',
                     b'{"enabled":true,"T":104}', b" " * 1025):
            with self.subTest(data=data[:30]):
                self.assertEqual(self.request(data)[0], 400)
        self.assertEqual(self.arm.s.sent, [])

    def test_only_confirmed_light_switch_shows_the_light_face(self):
        self.now += FACE_SLEEP_AFTER + 1
        self.assertEqual(self.request()[0], 200)
        self.assertEqual(self.request(b'{"enabled":1}')[0], 400)
        with patch.object(self.arm.s, "write", side_effect=OSError("USB getrennt")):
            self.assertEqual(self.request(b'{"enabled":true}')[0], 503)
        self.assertEqual(self.brain.face, "sleepy")

        self.assertEqual(self.request(b'{"enabled":true}')[0], 200)
        self.assertEqual(self.brain.face, "light_on")
        self.assertEqual(self.request(b'{"enabled":false}')[0], 200)
        self.assertEqual(self.brain.face, "idle")

    def test_missing_arm_and_failed_transmission(self):
        self.robot.arm_dev = None
        self.assertEqual(self.request(), (200, {"available": False, "enabled": None}))
        self.assertEqual(self.request(b'{"enabled":true}')[0], 503)
        self.robot.arm_dev = self.arm
        self.robot.set_arm_light(True)
        with patch.object(self.arm.s, "write", side_effect=OSError("USB getrennt")):
            self.assertEqual(self.request(b'{"enabled":false}'), (503, {"error": "USB getrennt"}))
        self.assertIsNone(self.request()[1]["enabled"])
