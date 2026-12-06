import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler, Request

import cv2
import numpy as np

import calibration_web as cal
import real_robot
import roarm
import vision


class TableCameraFixture:
    """Lokaler Webtest mit synthetischem Kamerabild und ohne Gerätetreiber."""

    def __init__(self):
        self.frame = np.zeros((480, 640, 3), np.uint8)
        self.corners = [[510, 85], [145, 75], [65, 390], [565, 395]]
        cv2.fillConvexPoly(self.frame, np.int32(self.corners), (149, 156, 162))
        for corner in self.corners:
            cv2.drawMarker(self.frame, corner, (30, 30, 30))
        self.robot = real_robot.RealRobot.__new__(real_robot.RealRobot)
        r = self.robot
        v = vision.Vision.__new__(vision.Vision)
        v.reload_calib()
        r._table_lock, r._detect_lock, r._arm_lock, r._vision_lock = (threading.Lock() for _ in range(4))
        r.vision_mode = "auto"
        r._vision_generation = 0
        r._table_raw = lambda: self.frame.copy()
        r._table = (v, lambda: v.rectify_table(r._table_raw()))
        r._busy_until, r.arm, r.holding, r.arm_dev = 0, "home", None, None
        r.vision_brain = None
        r.table_watchers, r.table_dets, r.table_frame, r._tools_cache = 0, [], None, None


class CalibrationWebTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "calib.json"
        self.enterContext(patch.object(vision, "CALIB", str(self.path)))
        self.enterContext(patch.object(real_robot, "PICK_OFFSET", [0., 0.]))
        self.enterContext(patch.object(real_robot, "GRIP_SIDE", [10.]))
        for key in ("GRAB_TABLE", "Z_GRAB", "Z_ABOVE", "Z_FLOOR"):
            self.enterContext(patch.object(roarm, key, getattr(roarm, key)))
        self.fixture = TableCameraFixture()
        self.robot = self.fixture.robot
        server = real_robot.serve(self.robot, 0, host="::1")
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.base = f"http://[::1]:{server.server_port}"
        self.opener = build_opener(ProxyHandler({}))

    def request(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        request = Request(self.base + path, data=data, headers={"Content-Type": "application/json"})
        try:
            return self.opener.open(request, timeout=5)
        except HTTPError as err:
            self.addCleanup(err.close)
            raise

    def api(self, path, body=None):
        with self.request(path, body) as response:
            return json.load(response)

    def test_preview_save_reload_in_live_pipeline(self):
        with self.request("/armtest") as page:
            self.assertIn(b"cal-camera", page.read())
        with self.request("/armcal/raw.jpg") as response:
            raw = cv2.imdecode(np.frombuffer(response.read(), np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(raw.shape, self.fixture.frame.shape)
        before = self.api("/armcal/state")
        draft = before["draft"]
        draft.update(raw_pixels=self.fixture.corners, curvature=0.16, mirror_x=True,
                     camera_height_m=1., table_height_m=.45, pick_offset_mm=[5., -4.])
        body = {"draft": draft, "revision": before["revision"], "probe_pixel": [300, 240], "probe_height_mm": 35}
        preview = self.api("/armcal/preview", body)
        self.assertEqual(len(preview["outline"]), 4)
        np.testing.assert_allclose(preview["outline"][0][0], self.fixture.corners[0], atol=.01)
        self.assertGreater(len(preview["grid"]), 4)
        self.assertEqual(preview["probe"]["grip_projected_height_mm"], draft["grab_table_mm"])
        self.assertFalse(self.path.exists())
        self.robot._tools_cache = (123, {"wrench": (.22, .1)})
        after = self.api("/armcal/save", body)
        self.assertEqual(after, self.api("/armcal/state"))
        self.assertIsNone(self.robot._tools_cache)
        self.assertEqual(real_robot.PICK_OFFSET, [5, -4])
        v, grab = self.robot.table_source()
        self.assertFalse(np.array_equal(grab(), self.fixture.frame))
        xy = v.table_calibration.raw_to_arm(body["probe_pixel"], .035) * 1000
        np.testing.assert_allclose(xy, preview["probe"]["xy_mm"])
        with self.assertRaises(HTTPError) as err:
            self.api("/armcal/save", body)
        self.assertEqual(err.exception.code, 409)

    def test_invalid_optics_or_partial_legacy_offset_does_not_change_live_calibration(self):
        before = self.api("/armcal/state")
        before["draft"].update(raw_pixels=self.fixture.corners, curvature=3.)
        with self.assertRaises(HTTPError) as err:
            self.api("/armcal/save", before)
        self.assertEqual(err.exception.code, 400)
        self.assertFalse(self.path.exists())
        with self.request("/armtest/offset?dx=7&dy=8&dz=omitted") as response:
            self.assertEqual(response.status, 200)
        self.assertFalse(self.path.exists())
        self.assertEqual(real_robot.PICK_OFFSET, [0., 0.])
        self.robot.holding = "ratchet"
        with self.assertRaises(HTTPError) as err:
            self.api("/armcal/control", {"action": "loose"})
        self.assertEqual(err.exception.code, 409)

    def test_workspace_works_without_camera_and_survives_a_pending_camera_save(self):
        camera = self.api("/armcal/state")
        initial = self.api("/armcal/workspace")
        payload = json.loads(json.dumps(initial))
        payload["arm_workspace"]["zones"] = [
            {"name": "Kamerahalter", "points_mm": [[200, 150, 100], [240, 190, 160]]}]
        payload["grasp_settings"] = {"max_opening_mm": 35, "max_skew_deg": 20}
        with patch.object(self.robot, "table_raw_frame", side_effect=RuntimeError("Kamera aus")):
            saved = self.api("/armcal/workspace", payload)
            self.assertEqual(self.api("/armcal/workspace"), saved)
            self.assertEqual(self.robot.grasp_settings, payload["grasp_settings"])
            with self.assertRaises(HTTPError) as err:
                self.api("/armcal/workspace", initial)
            self.assertEqual(err.exception.code, 409)
        camera["draft"]["raw_pixels"] = self.fixture.corners
        self.api("/armcal/save", camera)
        self.assertEqual(self.api("/armcal/workspace"), saved)
        self.assertEqual(cal.read_record(self.path)[0]["arm_workspace"], saved["arm_workspace"])

    def test_motor_controls_emit_only_successful_torque_changes(self):
        self.enterContext(patch.dict(real_robot.ARMCAL, loose=False))
        show = self.enterContext(patch.object(self.robot.vision_brain, "show_reaction"))
        path = "/armcal/control"
        self.api(path, {"action": "loose"})  # Arm fehlt
        self.robot.arm_dev = SimpleNamespace(torque=Mock())
        self.api("/armcal/status")
        self.api(path, {"action": "reset"})  # Motoren sind bereits fest
        self.robot.arm_dev.torque.side_effect = OSError("USB getrennt")
        with self.assertRaises(HTTPError):
            self.api(path, {"action": "loose"})
        show.assert_not_called()

        self.robot.arm_dev.torque.side_effect = None
        self.api(path, {"action": "loose"})
        self.api(path, {"action": "loose"})
        self.api("/armcal/status")
        self.api(path, {"action": "reset"})
        self.assertEqual(show.call_args_list, [call("releasing"), call("holding")])

    def test_invalid_workspace_edits_keep_last_saved_profile(self):
        state = self.api("/armcal/workspace")
        state["arm_workspace"]["zones"] = [{"name": "Werkbank", "points_mm": [[0, 0, 0], [1, 1, 0]]}]
        with self.assertRaises(HTTPError) as err:
            self.api("/armcal/workspace", state)
        self.assertEqual(err.exception.code, 400)
        state["arm_workspace"]["zones"] = []
        state["grasp_settings"]["max_skew_deg"] = -1
        with self.assertRaises(HTTPError) as err:
            self.api("/armcal/workspace", state)
        self.assertEqual(err.exception.code, 400)
        self.assertFalse(self.path.exists())

    def test_workspace_accepts_all_advertised_zones_and_teach_points(self):
        state = self.api("/armcal/workspace")
        points = [[i / 10, i / 20, i / 30] for i in range(256)]
        state["arm_workspace"]["zones"] = [
            {"name": f"Zone {i}", "points_mm": points} for i in range(32)]
        saved = self.api("/armcal/workspace", state)
        self.assertEqual(self.api("/armcal/workspace"), saved)
        self.assertEqual(saved["arm_workspace"]["zones"], state["arm_workspace"]["zones"])

    def test_grasp_limits_apply_at_the_measured_grasp_point(self):
        v = self.robot._table[0]
        v.H = np.diag([.001, .001, 1.])
        self.robot.table_dets = [{"name": "pliers", "center": (250, 0), "angle": 0.1, "conf": 1,
                                 "poly": [[220, -20], [280, -20], [280, 20], [220, 20]]}]
        self.robot.grasp_settings = {"max_opening_mm": 45, "max_skew_deg": 15}
        self.assertIsNone(self.robot.grasp_problem("pliers"))
        self.robot.grasp_settings["max_opening_mm"] = 39
        self.assertEqual(self.robot.grasp_problem("pliers"), "wide")
        self.robot.grasp_settings["max_skew_deg"] = 5
        self.assertEqual(self.robot.grasp_problem("pliers"), "skew")

    def test_changing_grasp_limits_revokes_an_existing_camera_pick(self):
        state = self.api("/armcal/workspace")
        self.robot.grasp_settings = state["grasp_settings"]
        v = self.robot._table[0]
        v.H = np.diag([.001, .001, 1.])
        det = {"name": "pliers", "center": (250, 0), "angle": 0., "conf": 1.,
               "poly": np.float32([[200, -15], [300, -15], [300, 15], [200, 15]])}
        with patch.object(v, "detect", return_value=[det]):
            pose = self.robot.tool_poses()["pliers"]
            self.assertIsNone(self.robot.grasp_problem("pliers"))
            state["grasp_settings"]["max_opening_mm"] = 20
            self.api("/armcal/workspace", state)
            self.assertFalse(self.robot.arm_pick("pliers", *pose.grasp_xy))
            self.robot.tool_poses()
            self.assertEqual(self.robot.grasp_problem("pliers"), "wide")


if __name__ == "__main__":
    unittest.main()
