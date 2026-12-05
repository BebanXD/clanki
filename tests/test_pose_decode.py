import unittest

import numpy as np

from vision import decode_pose


def pose_grid(size):
    return {f"score{size}": np.zeros((size, size, 1), np.float32),
            f"box{size}": np.full((size, size, 64), -1000.0, np.float32),
            f"pose{size}": np.zeros((size, size, 51), np.float32)}


def candidate(outs, size, cell, box, score, raw_pose):
    """Erzeugt eine exakt decodierbare Box: ganz- und halbzahlige DFL-Abstände auf einem 64er Eingabebild."""
    x, y = cell
    step = 64 / size
    cx, cy = (x + .5) * step, (y + .5) * step
    x1, y1, x2, y2 = box
    sides = np.array([cx - x1, cy - y1, x2 - cx, y2 - cy]) / step
    logits = outs[f"box{size}"][y, x].reshape(4, 16)
    for row, distance in zip(logits, sides):
        row[int(np.floor(distance))] = row[int(np.ceil(distance))] = 0
    outs[f"score{size}"][y, x, 0] = score
    outs[f"pose{size}"][y, x] = raw_pose.ravel()


class PoseDecodeTest(unittest.TestCase):
    def test_confidence_threshold_and_empty_nms(self):
        outs = pose_grid(8)
        self.assertEqual(decode_pose(outs, 64, 64, .25), [])
        k = np.zeros((17, 3), np.float32)
        for threshold in (.25, .4):
            limit = np.float32(threshold)
            below, above = np.nextafter(limit, np.float32(0)), np.nextafter(limit, np.float32(1))
            for score in (below, limit, above):
                with self.subTest(threshold=threshold, score=score):
                    candidate(outs, 8, (2, 2), [0, 0, 48, 48], score, k)
                    result = decode_pose(outs, 64, 64, threshold)
                    # OpenCV NMSBoxes übernimmt nur Scores strikt oberhalb seiner Schwelle.
                    self.assertEqual([person[0] for person in result], [float(above)] if score == above else [])

    def test_nms_order_boxes_and_corresponding_keypoints_across_grids(self):
        outs = {**pose_grid(8), **pose_grid(4)}
        near, far = [0, 0, 48, 48], [48, 48, 64, 64]
        pose = np.column_stack((np.arange(17), -np.arange(17), np.zeros(17))).astype(np.float32)
        candidate(outs, 8, (2, 2), near, .5, np.zeros_like(pose))
        candidate(outs, 4, (1, 1), near, .875, pose)
        candidate(outs, 8, (6, 6), far, .75, -pose)
        first, second = decode_pose(outs, 64, 64, .4)
        self.assertEqual((first[0], second[0]), (.875, .75))
        for result, box, raw, cell, step in [(first, near, pose, 1, 16), (second, far, -pose, 6, 8)]:
            np.testing.assert_array_equal(result[1], box)
            self.assertEqual(result[2].dtype, np.float32)
            np.testing.assert_array_equal(result[2][:, :2], (raw[:, :2] * 2 + cell) * step)
            np.testing.assert_array_equal(result[2][:, 2], np.full(17, .5))

    def test_batch_keeps_each_heads_numerical_precision(self):
        grids = []
        for size, index, dtype, score in [(8, 1, np.float16, .875), (4, 3, np.float32, .75)]:
            grid = pose_grid(size)
            grid[f"score{size}"][index, index] = score
            logits = -2.1 * np.abs(np.arange(16) - 1.2)
            grid[f"box{size}"] = grid[f"box{size}"].astype(dtype)
            grid[f"box{size}"][index, index] = np.tile(logits, 4)
            grids.append(grid)
        expected = [decode_pose(g, 64, 64, .4)[0] for g in grids]
        both = decode_pose({**grids[0], **grids[1]}, 64, 64, .4)
        self.assertEqual(len(both), 2)
        for (score, box, kpts), (wanted, coords, points) in zip(both, expected):
            self.assertEqual(score, wanted)
            np.testing.assert_array_equal(box, coords)
            np.testing.assert_array_equal(kpts, points)
