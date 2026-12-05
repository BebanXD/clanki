import unittest
from unittest.mock import patch

import numpy as np

from vision import WhiteCapTracker


def person(box, conf, shift=0.0, evidence=2):
    points = np.zeros((17, 3))
    points[:5, :2] = [(77, 41), (89, 33), (65, 33), (103, 40), (51, 40)]
    points[:5, 0] += shift
    points[:5, 2] = 0.9
    return {"name": "person", "box": box, "conf": conf, "kpts": points, "evidence": evidence}


class DuplicateCapTest(unittest.TestCase):
    def setUp(self):
        score = patch("follow_appearance.white_cap_evidence", side_effect=lambda frame, d: d["evidence"])
        self.score = score.start()
        self.addCleanup(score.stop)
        self.tracker = WhiteCapTracker()
        self.full = person([10, 5, 150, 210], 0.8)
        self.partial = person([32, 9, 144, 136], 0.5, shift=4.0)

    def test_selects_one_duplicate_and_scores_each_box_once(self):
        seen, ambiguous = self.tracker.choose(None, [self.partial, self.full], 0)
        self.assertIs(seen, self.full)
        self.assertFalse(ambiguous)
        self.assertEqual(self.score.call_count, 2)

    def test_prefers_the_previous_body_box_for_steering(self):
        self.tracker.choose(None, [self.partial], 0)
        seen, ambiguous = self.tracker.choose(None, [self.full, self.partial], 0.2)
        self.assertIs(seen, self.partial)
        self.assertFalse(ambiguous)
        self.partial["evidence"] = 1
        self.full["evidence"] = 1
        self.assertIs(self.tracker.choose(None, [self.full, self.partial], 0.4)[0], self.partial)

    def test_distinct_faces_stay_ambiguous_even_with_identical_body_boxes(self):
        for offset in (10, 24):
            with self.subTest(offset=offset):
                second = person(self.full["box"], 0.99, shift=offset)
                self.assertEqual(self.tracker.choose(None, [self.full, second], 0), (None, True))
        # A nahe B und B nahe C genügt nicht: A und C müssen auch zueinander passen.
        close = person(self.full["box"], 0.99, shift=5)
        third = person(self.full["box"], 0.9, shift=10)
        self.assertEqual(self.tracker.choose(None, [close, self.full, third], 0), (None, True))

    def test_requires_body_overlap_and_corresponding_confident_face_points(self):
        missing_eye = person(self.partial["box"], 0.8)
        missing_eye["kpts"][2, 2] = 0.3
        small_body = person([45, 28, 110, 82], 0.8)
        wrong_ear = person(self.partial["box"], 0.8)
        wrong_ear["kpts"][3, 0] += 12
        for other in (dict(self.partial, kpts=None), missing_eye, small_body, wrong_ear):
            with self.subTest(other=other["box"]):
                self.assertEqual(self.tracker.choose(None, [self.full, other], 0), (None, True))


if __name__ == "__main__":
    unittest.main()
