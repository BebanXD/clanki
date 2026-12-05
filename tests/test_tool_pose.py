import math
import unittest

import cv2
import numpy as np

from vision import Vision, grasp_check, make_calib, to_table, tool_grasp_check


class TablePoseTests(unittest.TestCase):
    def setUp(self):
        # Schräge Kamera: Pixel-x zeigt ungefähr in die negative Arm-y-Richtung.
        self.vision = Vision.__new__(Vision)
        self.vision.H = make_calib([(110, 75), (510, 100), (580, 510), (40, 390)])

    def detection(self, center, size, angle_deg, confidence=0.9, name="wrench"):
        corners = cv2.boxPoints((center, size, angle_deg)).reshape(-1, 1, 2)
        pixels = cv2.perspectiveTransform(corners, np.linalg.inv(self.vision.H))[:, 0]
        return {"name": name, "conf": confidence, "poly": pixels,
                "center": cv2.minAreaRect(pixels)[0]}

    def test_projected_outline_recovers_table_pose(self):
        center = (0.24, -0.02)
        for angle in (-80, -20, 0, 40, 90, 180):
            with self.subTest(angle=angle):
                tool = self.detection(center, (0.10, 0.02), angle)
                pose = self.vision.tool_poses([tool])["wrench"]
                self.assertAlmostEqual(pose.x, center[0], places=6)
                self.assertAlmostEqual(pose.y, center[1], places=6)
                self.assertAlmostEqual(math.remainder(pose.angle - math.radians(angle), math.pi), 0, places=5)
                self.assertAlmostEqual(pose.length, 0.10, places=6)
                self.assertAlmostEqual(pose.width, 0.02, places=6)

    def test_pose_belongs_to_best_recognized_instance(self):
        best = self.detection((0.2, 0.0), (0.08, 0.01), 30)
        second = self.detection((0.3, 0.1), (0.07, 0.02), 80, confidence=0.7)
        unknown = dict(second, name="unknown")
        people = dict(second, name="person")
        result = self.vision.tool_poses([best, people, second, unknown])
        self.assertEqual(list(result), ["wrench"])
        self.assertAlmostEqual(result["wrench"].x, 0.2, places=6)

    def test_taught_grip_is_separate_from_the_outline_center(self):
        tool = self.detection((.24, 0), (.10, .02), 0)
        tool["center"] = tuple(tool["poly"][:2].mean(axis=0))
        pose = self.vision.tool_poses([tool])["wrench"]
        self.assertEqual(pose.grasp_xy, to_table(self.vision.H, tool["center"]))
        self.assertGreater(math.dist(pose.grasp_xy, (pose.x, pose.y)), .005)

    def ratchet(self, head_x, direction, length=.14):
        outline = np.float32([(0, -.015), (.030, -.015), (.030, -.006), (length, -.006),
                              (length, .006), (.030, .006), (.030, .015), (0, .015)])
        outline[:, 0] = head_x + direction * outline[:, 0]
        inverse = np.linalg.inv(self.vision.H)
        pixels = cv2.perspectiveTransform(outline.reshape(-1, 1, 2), inverse)[:, 0]
        head_center = cv2.perspectiveTransform(
            np.float32([[[head_x + direction * .015, 0]]]), inverse
        )[0, 0]
        axis = cv2.perspectiveTransform(
            np.float32([[[head_x + direction * .016, 0]]]), inverse
        )[0, 0] - head_center
        return {"name": "ratchet", "conf": .9, "poly": pixels,
                "center": tuple(head_center), "angle": math.atan2(axis[1], axis[0])}

    def test_ratchet_uses_121_mm_from_wider_end_in_both_orientations(self):
        for head, direction in ((.1, 1), (.24, -1)):
            with self.subTest(head=head):
                det = self.ratchet(head, direction)
                pose = self.vision.tool_poses([det])["ratchet"]
                self.assertAlmostEqual(pose.grasp_xy[0], head + direction * .121, places=6)
                self.assertAlmostEqual(pose.grasp_xy[1], 0, places=6)
                self.assertEqual(self.vision.tools([det])["ratchet"], pose.grasp_xy)

    def test_ratchet_width_is_checked_at_handle_instead_of_detected_head(self):
        det = self.ratchet(.1, 1)
        self.assertEqual(grasp_check(self.vision.H, det["poly"], det["center"], det["angle"],
                                     max_opening_mm=20), "wide")
        self.assertIsNone(tool_grasp_check(self.vision.H, det, max_opening_mm=20))
        self.assertEqual(tool_grasp_check(self.vision.H, det, max_opening_mm=8), "wide")

    def test_ratchet_still_checks_the_measured_angle_against_the_arm(self):
        det = self.ratchet(.1, 1)
        outline = cv2.perspectiveTransform(det["poly"].reshape(-1, 1, 2), self.vision.H)
        across_arm = outline[..., ::-1].copy()
        across_arm[..., 0] += .25
        det["poly"] = cv2.perspectiveTransform(across_arm, np.linalg.inv(self.vision.H))[:, 0]
        self.assertIn("ratchet", self.vision.tool_poses([det]))
        self.assertEqual(tool_grasp_check(self.vision.H, det, max_skew_deg=25), "skew")

    def test_unmeasured_ratchet_does_not_fall_back_to_detector_center(self):
        short = self.ratchet(.1, 1, length=.10)
        symmetric = self.detection((.23, 0), (.14, .02), 0, name="ratchet")
        for det in (short, symmetric):
            with self.subTest(det=det):
                self.assertEqual(self.vision.tools([det]), {})
                self.assertEqual(self.vision.tool_poses([det]), {})
                self.assertEqual(tool_grasp_check(self.vision.H, det), "unmeasured")

    def test_uncertain_axis_preserves_position_lookup_and_blocks_pose(self):
        square = self.detection((0.23, 0.0), (0.045, 0.044), 42)
        self.assertIn("wrench", self.vision.tools([square]))
        for poly in (square["poly"], None, [], [[1, 1], [1, 2], [1, 3]]):
            with self.subTest(poly=poly):
                self.assertEqual(self.vision.tool_poses([dict(square, poly=poly)]), {})
        self.vision.H = None
        self.assertEqual(self.vision.tool_poses([square]), {})


if __name__ == "__main__":
    unittest.main()
