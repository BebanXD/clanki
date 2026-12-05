import math
import unittest

import cv2
import numpy as np

from vision import Vision, make_calib, to_table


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
