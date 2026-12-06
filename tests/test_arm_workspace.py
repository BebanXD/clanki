"""Geometrie, Port-Schreibgrenze und Handführung vollständig ohne Hardware prüfen."""

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from arm_workspace import L2, L3, MotionDenied, Workspace, _joint_bounds, elbow_position
from roarm import FakeSerial, RoArm


def zone(name, a, b):
    return {"name": name, "points_mm": [a, b]}


def workspace(*zones, **settings):
    return Workspace.from_record({"arm_workspace": {"zones": list(zones), **settings}})


class GeometryTests(unittest.TestCase):
    def test_preview_elbow_preserves_both_arm_lengths(self):
        for tcp in ((220, 0, 100), (-180, 70, 130), (240, -190, -60)):
            with self.subTest(tcp=tcp):
                elbow = elbow_position(tcp)
                self.assertAlmostEqual(math.dist((0, 0, 0), elbow), L2)
                self.assertAlmostEqual(math.dist(elbow, tcp), L3)
        self.assertIsNone(elbow_position((0, 0, 40)))
        self.assertIsNone(elbow_position((600, 0, 100)))

    def test_taught_points_enclose_whole_keepout_and_clearance(self):
        data = zone("Tischbein", (220, -2, 95), (226, 2, 105))
        guard = workspace(data)
        with self.assertRaisesRegex(MotionDenied, "Tischbein"):
            guard.check_target((220, 0, 100))
        self.assertEqual(Workspace.from_record({"arm_workspace": guard.as_dict()}), guard)
        with self.assertRaises(ValueError):
            workspace(zone("flach", [1, 2, 3], [2, 4, 3]))
        with self.assertRaises(ValueError):
            workspace(data, data)
        with self.assertRaises(ValueError):
            workspace(gripper_width_mm=float("nan"))

    def test_swept_elbow_blocks_motion_with_clear_tcp_segment(self):
        start, end = (160, -240, 100), (160, 240, 100)
        forbidden = zone("Kabel", (99, -1, 99), (101, 1, 101))
        guard = workspace(
            forbidden, gripper_length_mm=20, gripper_width_mm=10, gripper_height_mm=10, clearance_mm=0
        )
        guard.check_target(start)
        guard.check_target(end)
        with self.assertRaisesRegex(MotionDenied, "Oberarm|Unterarm"):
            guard.check_path(start, end)
        workspace(zone("abseits", (-460, 330, -410), (-410, 380, -365))).check_path(start, end)

    def test_gripper_dimensions_change_clearance(self):
        obstacle = zone("Werkbank", (375, 20, 115), (380, 25, 120))
        workspace(
            obstacle, gripper_length_mm=25, gripper_width_mm=30, gripper_height_mm=40, clearance_mm=0
        ).check_target((240, 0, 120))
        with self.assertRaisesRegex(MotionDenied, "Greifer"):
            workspace(obstacle, gripper_length_mm=180, clearance_mm=0).check_target((240, 0, 120))

    def test_unreachable_mid_path_axis_and_discontinuous_yaw(self):
        guard = workspace()
        for start, end in [
            ((270, 0, 100), (700, 0, 100)),
            ((200, 0, 150), (-200, 0, 150)),
            ((-220, 2, 100), (-220, -2, 100)),
        ]:
            with self.subTest(start=start, end=end), self.assertRaises(MotionDenied):
                guard.check_path(start, end)


class ReportingSerial(FakeSerial):
    missing = False
    joints = True

    def write(self, data):
        super().write(data)
        cmd = json.loads(data)
        if cmd["T"] != 105:
            return
        self.buf = b""
        if self.missing:
            return
        x, y, z = self.pos
        fb = {"T": 1051, "x": x, "y": y, "z": z, "t": self.t}
        if self.joints:
            fb.update(zip(("b", "s", "e"), (lo for lo, hi in _joint_bounds(self.pos, 0.0))))
        self.buf = json.dumps(fb).encode() + b"\n"


class DriverTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "calib.json"
        self.outside = zone("Schrank", (-490, 345, -450), (-425, 412, -300))
        self.path.write_text(json.dumps({"arm_workspace": workspace(self.outside).as_dict()}))
        self.arm = RoArm("test", serial_cls=ReportingSerial, calibration_path=self.path)

    def motion(self):
        return [c for c in self.arm.s.sent if c["T"] != 105]

    def test_guard_loaded_before_first_motion_and_enforces_direct_commands(self):
        with self.assertRaises(MotionDenied):
            self.arm.home()
        with self.assertRaises(MotionDenied):
            self.arm.send(T=102, base=0, shoulder=0, elbow=3.14)
        with self.assertRaises(MotionDenied):
            self.arm.send(T=121, joint=1, angle=0)
        with self.assertRaises(MotionDenied):
            self.arm.move(800, 0, 200)
        self.assertEqual(self.motion(), [])
        self.arm.rest()
        self.assertTrue(all(c["T"] == 104 for c in self.motion()))
        self.assertEqual(self.arm.pos, (60, 0, 235))

    def test_rear_axis_legacy_move_and_grip_need_no_extra_feedback_if_zones_empty(self):
        self.arm.set_workspace(workspace())
        self.arm.s.pos = (-280, 0, 130)
        self.arm.grip(False, wait=False)
        self.arm.move(-275, 0, 130, wait=False)
        self.assertEqual([cmd["T"] for cmd in self.arm.s.sent], [106, 104])
        workspace(self.outside).check_path((-275, 1, 130), (-270, 0, 130))

    def test_rear_handover_stays_subject_to_the_workspace_check(self):
        with self.assertRaises(MotionDenied):
            self.arm.handover()
        self.assertEqual(self.motion(), [])

        self.arm.s.pos = (-275, 0, 200)
        self.arm.handover()
        self.assertEqual([(cmd["x"], cmd["y"], cmd["z"]) for cmd in self.motion()], [(-300, 0, 200)])

    def test_pick_approaches_slowly_and_retreats_without_closing_if_vetoed(self):
        with patch("roarm.time.sleep"):
            self.assertFalse(self.arm.pick(250, 10, at_bottom=lambda: False))
        open_jaw, approach, descent, retreat = self.motion()
        self.assertEqual(open_jaw["T"], 106)
        self.assertEqual(open_jaw["cmd"], 1.57)
        self.assertEqual(approach["spd"], 1.0)
        self.assertLess(descent["z"], approach["z"])
        self.assertEqual(retreat["z"], approach["z"])
        self.assertEqual(self.arm.t, open_jaw["cmd"])

    def test_jaw_checks_body_and_only_changes_state_after_acceptance(self):
        obstacle = zone("Halter", (234, -1, 232), (240, 2, 239))
        self.arm.set_workspace(workspace(obstacle))
        with self.assertRaises(MotionDenied):
            self.arm.grip(True, wait=False)
        self.assertEqual(self.motion(), [])
        self.assertEqual(self.arm.t, 1.57)
        self.arm.set_workspace(workspace(self.outside))
        self.arm.grip(True, wait=False)
        self.assertEqual([c["T"] for c in self.motion()], [106])

    def test_lost_feedback_or_missing_joints_block_movement(self):
        self.arm.check_stationary()
        self.arm.s.joints = False
        with self.assertRaises(MotionDenied):
            self.arm.move(245, 0, 230)
        self.arm.s.missing = True
        with patch("roarm.time.monotonic", side_effect=[0, 2]):
            with self.assertRaises(MotionDenied):
                self.arm.grip(True, wait=False)
        self.assertTrue(math.isinf(self.arm.feedback_age_s))
        self.assertIsNone(self.arm.pos)
        self.assertEqual(self.motion(), [])

    def test_reengage_requires_return_to_known_hold_with_new_zone_active(self):
        self.arm.torque(False)
        home = self.arm.s.pos
        self.arm.s.pos = (255, 0, 199)
        with self.assertRaisesRegex(MotionDenied, "Freigabeposition"):
            self.arm.torque(True)
        with self.assertRaises(MotionDenied):
            self.arm.move(255, 1, 200)
        self.assertFalse(any(c == {"T": 210, "cmd": 1} for c in self.motion()))
        self.arm.s.pos = home
        self.arm.torque(True)
        self.assertEqual(self.motion()[-1], {"T": 210, "cmd": 1})

    def test_exact_jog_rejects_table_floor_instead_of_clamping(self):
        with patch("roarm.Z_FLOOR", 70):
            with self.assertRaisesRegex(MotionDenied, "Tischgrenze"):
                self.arm.move(270, 20, 69, exact=True)
        self.assertEqual(self.motion(), [])

    def test_exact_jog_preserves_the_measured_jaw_angle_after_teaching(self):
        self.arm.s.t = 2.45
        self.arm.move(250, 10, 225, exact=True)
        self.assertEqual([cmd["t"] for cmd in self.motion()], [2.45])
        self.assertEqual(self.arm.t, 2.45)


if __name__ == "__main__":
    unittest.main()
