import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, call, patch
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler, Request

import cv2
import numpy as np

import calibration_web as cal
import real_robot
import roarm
import vision
from brain import Brain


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
        r._arm_jobs, r.manual_grip, r.dropped = 0, False, False
        r._handover_lock, r._handover_motion = threading.Lock(), None
        r.base, r.v, r.w = None, 0, 0
        r.front_view, r.front_active, r.table_active = None, False, False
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
        self.enterContext(patch.dict(real_robot.ARMCAL, {"pairs": [], "arm": None, "loose": False,
                                                        "msg": ""}, clear=True))
        self.enterContext(patch.dict(real_robot.ARMTEST, {"running": False, "msg": ""}, clear=True))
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
        robot = self.robot
        show = self.enterContext(patch.object(robot.vision_brain, "show_reaction"))
        path = "/armcal/control"
        with self.assertRaises(HTTPError) as err:
            self.api(path, {"action": "loose"})
        self.assertEqual(err.exception.code, 409)

        robot.arm_dev = Mock(teach_return_xyz=None)
        torque = robot.arm_dev.torque
        self.api("/armcal/status")
        with self.assertRaises(HTTPError) as err:
            self.api(path, {"action": "reset"})
        self.assertEqual(err.exception.code, 409)
        torque.assert_not_called()

        torque.side_effect = OSError("USB getrennt")
        with self.assertRaises(HTTPError) as err:
            self.api(path, {"action": "loose"})
        self.assertEqual(err.exception.code, 503)
        self.assertFalse(self.api("/armcal/status")["loose"])
        show.assert_not_called()

        torque.side_effect = None
        self.assertTrue(self.api(path, {"action": "loose"})["loose"])
        with self.assertRaises(HTTPError) as err:
            self.api(path, {"action": "loose"})
        self.assertEqual(err.exception.code, 409)
        show.assert_called_once_with("releasing")

        torque.side_effect = OSError("USB getrennt")
        with self.assertRaises(HTTPError) as err:
            self.api(path, {"action": "reset"})
        self.assertEqual(err.exception.code, 503)
        self.assertTrue(self.api("/armcal/status")["loose"])
        show.assert_called_once_with("releasing")

        torque.side_effect = None
        self.assertFalse(self.api(path, {"action": "reset"})["loose"])
        self.assertEqual(torque.call_args_list, [call(False), call(False), call(True), call(True)])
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

    def test_static_grips_and_hand_guidance_accept_profiles_without_moving(self):
        r = self.robot
        r.arm_dev = Mock(pos=None)
        r.vision_brain = Brain(r)
        for arm, holding, manual, loose in (("home", None, True, False), ("holding", "pliers", False, False),
                                            ("handover", "pliers", False, False), ("blocked", None, True, False),
                                            ("home", None, False, True)):
            with self.subTest(arm=arm, loose=loose):
                r.arm, r.holding, r.manual_grip = arm, holding, manual
                real_robot.ARMCAL["loose"] = loose
                if holding:
                    r.vision_brain.state = "HANDOVER"
                    r.vision_brain.stop()
                    r.vision_brain.tick(.05)
                    self.assertEqual(r.vision_brain.state, "IDLE")
                blocked = self.api("/armcal/status")["blocked"]
                self.assertIsNone(blocked["save"])
                self.assertIsNone(blocked["position"])
                self.assertTrue(blocked["grip"])
                self.assertTrue(blocked["loose"])
                state = self.api("/armcal/state")
                state["draft"].update(raw_pixels=self.fixture.corners)
                state["draft"]["pick_offset_mm"][0] += 1
                self.api("/armcal/save", state)
                workspace = self.api("/armcal/workspace")
                workspace["grasp_settings"]["max_skew_deg"] += 1
                self.api("/armcal/workspace", workspace)
                self.assertEqual((r.arm, r.holding, r.manual_grip, real_robot.ARMCAL["loose"]),
                                 (arm, holding, manual, loose))
        r.arm_dev.torque.assert_not_called()
        r.arm_dev.grip.assert_not_called()
        r.arm_dev.move.assert_not_called()

    def test_camera_offline_uses_only_previously_saved_resolution(self):
        state = self.api("/armcal/state")
        state["draft"]["raw_pixels"] = self.fixture.corners
        with patch.object(self.robot, "table_raw_frame", side_effect=RuntimeError("Kamera aus")):
            for path, body in (("/armcal/state", None), ("/armcal/save", state), ("/armcal/preview", state)):
                with self.assertRaises(HTTPError) as err:
                    self.api(path, body)
                self.assertEqual(err.exception.code, 503)
        self.api("/armcal/save", state)
        self.robot.vision_mode = "off"
        with patch.object(self.robot, "table_raw_frame", side_effect=OSError("Kamera aus")):
            draft = self.api("/armcal/state")
            draft["draft"]["pick_offset_mm"][0] += 4
            self.assertTrue(self.api("/armcal/preview", draft)["outline"])
            self.assertEqual(self.api("/armcal/save", draft)["draft"]["image_size"], [640, 480])
            self.assertEqual(self.api("/armcal/state")["draft"]["pick_offset_mm"], [4, 0])

    def test_recognition_pause_allows_static_grip_and_hand_guidance(self):
        r = self.robot
        r.vision_brain = Brain(r)
        r.arm_dev = Mock()
        r.arm, r.holding = "handover", "pliers"
        r.vision_brain.state = "HANDOVER"
        with self.assertRaisesRegex(RuntimeError, "HANDOVER"):
            r.set_vision_mode("off")
        r.vision_brain.stop()
        r.vision_brain.tick(.05)
        r.set_vision_mode("off")
        self.assertEqual((r.vision_mode, r.arm, r.holding), ("off", "handover", "pliers"))
        r.set_vision_mode("on")
        r.arm, r.holding = "home", None
        real_robot.ARMCAL["loose"] = True
        r.set_vision_mode("off")
        self.assertTrue(real_robot.ARMCAL["loose"])
        r.set_vision_mode("on")
        real_robot.ARMTEST["running"] = True
        with self.assertRaisesRegex(RuntimeError, "Greiftest"):
            r.set_vision_mode("off")
        r.arm_dev.torque.assert_not_called()
        r.arm_dev.grip.assert_not_called()

    def test_profile_save_waits_for_read_only_poll(self):
        r = self.robot
        r.holding, r.arm = "pliers", "holding"
        workspace = self.api("/armcal/workspace")
        poll_busy, release_poll, save_started = threading.Event(), threading.Event(), threading.Event()

        def feedback():
            poll_busy.set()
            release_poll.wait(3)
            return {"t": 2.85}

        r.arm_dev = Mock(feedback=feedback)
        def save_profile():
            save_started.set()
            return real_robot.workspace_api(r, workspace)

        with ThreadPoolExecutor(max_workers=2) as pool:
            read = pool.submit(r._poll_grip)
            self.assertTrue(poll_busy.wait(1))
            save = pool.submit(save_profile)
            try:
                self.assertTrue(save_started.wait(1))
                with self.assertRaises(TimeoutError):
                    save.result(timeout=.05)
            finally:
                release_poll.set()
            read.result(timeout=3)
            self.assertEqual(save.result(timeout=3), workspace)
        self.assertEqual(r.holding, "pliers")

    def test_save_during_real_job_stays_blocked_after_stop_until_motion_finishes(self):
        r = self.robot
        r.arm_dev = Mock(pos=None)
        r.vision_brain = Brain(r)
        camera, workspace = self.api("/armcal/state"), self.api("/armcal/workspace")
        camera["draft"]["raw_pixels"] = self.fixture.corners
        running, finish, workers = threading.Event(), threading.Event(), []

        def move(device):
            workers.append(threading.current_thread())
            running.set()
            finish.wait(5)

        r._arm_job(move, 0)
        self.assertTrue(running.wait(1))
        try:
            r.vision_brain.stop()
            r.vision_brain.tick(.05)
            for path, payload in (("/armcal/save", camera), ("/armcal/workspace", workspace),
                                  ("/armcal/control", {"action": "loose"})):
                with self.assertRaises(HTTPError) as err:
                    self.api(path, payload)
                self.assertEqual(err.exception.code, 409)
                self.assertIn("Armbewegung", json.load(err.exception)["error"])
            self.assertFalse(self.path.exists())
        finally:
            finish.set()
        workers[0].join(timeout=3)
        self.assertIsNone(self.api("/armcal/status")["blocked"]["save"])
        self.api("/armcal/save", camera)

    def test_motor_release_rechecks_base_and_job_and_excludes_drive_until_refixed(self):
        r = self.robot
        r.base, r.arm_dev, r.vision_brain = Mock(), Mock(teach_return_xyz=None), Brain(r)
        for state, v, pending in (("DRIVE", 0, False), ("IDLE", .2, False), ("IDLE", 0, True)):
            r.vision_brain.state, r.v, r.vision_brain.grip_pending = state, v, pending
            with self.assertRaises(HTTPError) as err:
                self.api("/armcal/control", {"action": "loose"})
            self.assertEqual(err.exception.code, 409)
        r.arm_dev.torque.assert_not_called()
        r.vision_brain.grip_pending = False
        entering_torque, proceed = threading.Event(), threading.Event()

        def torque(on):
            if not on:
                entering_torque.set()
                proceed.wait(3)

        r.arm_dev.torque.side_effect = torque
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(self.api, "/armcal/control", {"action": "loose"})
            self.assertTrue(entering_torque.wait(1))
            r.drive(.1, 0)
            self.assertEqual(r.v, 0)
            proceed.set()
            self.assertTrue(pending.result(timeout=3)["loose"])
        r.drive(.1, 0)
        self.assertEqual(r.v, 0)
        self.assertFalse(self.api("/armcal/control", {"action": "reset"})["loose"])
        r.drive(.1, 0)
        self.assertGreater(r.v, 0)

    def test_failed_movement_blocks_queued_release_before_arm_lock_is_handed_over(self):
        r = self.robot
        r.arm_dev = Mock()
        r.arm, r.holding = "holding", "pliers"
        handling_error, finish = threading.Event(), threading.Event()
        original_failure = r._arm_failed
        def delayed_failure(exc):
            handling_error.set()
            finish.wait(3)
            original_failure(exc)

        make_thread, workers = threading.Thread, []
        def record_worker(**kwargs):
            worker = make_thread(**kwargs)
            workers.append(worker)
            return worker

        with patch.object(r, "_arm_failed", delayed_failure), patch("real_robot.threading.Thread", side_effect=record_worker):
            try:
                r._arm_job(Mock(side_effect=RuntimeError("Fahrt nicht bestätigt")), 0)
                self.assertTrue(handling_error.wait(1))
                r.arm_release()
                self.assertTrue(r._arm_lock.locked())
                self.assertEqual(r.holding, "pliers")
            finally:
                finish.set()
                for worker in workers:
                    worker.join(timeout=3)
        r.arm_dev.release.assert_not_called()
        self.assertEqual(r.arm, "blocked")
        self.assertTrue(r.manual_grip)
        self.assertFalse(r.busy())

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
