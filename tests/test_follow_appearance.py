import unittest

import numpy as np

from follow_appearance import matches_appearance


class FollowAppearanceTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((220, 260, 3), 38, np.uint8)
        self.person = {"name": "person", "box": [60, 30, 180, 190]}

    def test_white_cap_and_copper_hair_without_pose(self):
        for color, expected, other in [((215, 225, 238), "white_cap", "red_hair"),
                                       ((45, 93, 164), "red_hair", "white_cap"),
                                       ((71, 33, 155), "red_hair", "white_cap")]:
            with self.subTest(color=color):
                self.frame[33:55, 96:144] = color
                self.assertTrue(matches_appearance(self.frame, self.person, expected))
                self.assertFalse(matches_appearance(self.frame, self.person, other))

    def test_pose_tracks_an_off_center_head(self):
        self.frame[33:54, 68:105] = 220
        self.assertFalse(matches_appearance(self.frame, self.person, "white_cap"))
        points = np.zeros((17, 3))
        points[:5] = [(89, 69, .9), (82, 65, .9), (93, 65, .8), (75, 66, .7), (150, 43, .1)]
        self.person["kpts"] = points
        self.assertTrue(matches_appearance(self.frame, self.person, "white_cap"))
        points[:, 2] = .1
        self.assertFalse(matches_appearance(self.frame, self.person, "white_cap"))

    def test_clothes_neighbour_and_background(self):
        for color, mode in [((225, 225, 225), "white_cap"), ((38, 48, 176), "red_hair")]:
            with self.subTest(mode=mode):
                self.frame[:] = 38
                self.frame[87:169, 79:161] = color  # Oberteil
                self.frame[33:54, 201:247] = color  # andere Person
                self.assertFalse(matches_appearance(self.frame, self.person, mode))
                self.frame[:] = color  # gleichfarbige Wand
                self.assertFalse(matches_appearance(self.frame, self.person, mode))

    def test_striped_background_is_not_a_cap(self):
        # Bei einer seitlich geneigten Person kann die Boxmitte neben dem Kopf liegen.
        for x in range(98, 144, 9):
            self.frame[30:57, x:x + 6] = 220
        self.assertFalse(matches_appearance(self.frame, self.person, "white_cap"))

    def test_copper_hair_with_a_bright_highlight(self):
        self.frame[33:55, 96:144] = (45, 93, 164)
        self.frame[33:55, 116:125] = 220
        self.assertTrue(matches_appearance(self.frame, self.person, "red_hair"))
        self.assertFalse(matches_appearance(self.frame, self.person, "white_cap"))

    def test_clipped_or_tiny_head_and_non_person(self):
        self.frame[33:55, 96:144] = 230
        for box in ([60, -8, 180, 190], [95, 30, 102, 50], [60, 215, 180, 310]):
            with self.subTest(box=box):
                self.assertFalse(matches_appearance(self.frame, dict(self.person, box=box), "white_cap"))
        self.assertFalse(matches_appearance(self.frame, dict(self.person, name="unknown"), "white_cap"))
