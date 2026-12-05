import unittest

import numpy as np

from follow_appearance import matches_appearance, white_cap_evidence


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

    def test_dim_and_warm_light(self):
        for color in [(133, 133, 133), (116, 132, 151)]:
            with self.subTest(color=color):
                self.frame[33:55, 96:144] = color
                self.assertEqual(white_cap_evidence(self.frame, self.person), 2)

    def test_partial_crown_can_only_sustain_an_existing_track(self):
        self.frame[33:55, 103:117] = 224
        self.assertEqual(white_cap_evidence(self.frame, self.person), 1)
        self.assertFalse(matches_appearance(self.frame, self.person, "white_cap"))
        self.frame[:55, 96:144] = 224  # durchgehender heller Pfosten vor dunkler Wand
        self.assertEqual(white_cap_evidence(self.frame, self.person), 0)

    def test_local_grey_patch_in_a_bright_scene(self):
        self.frame[:, :45] = 240
        self.frame[33:55, 96:144] = 135
        self.assertEqual(white_cap_evidence(self.frame, self.person), 1)

    def test_clipped_box_with_visible_face_and_crown(self):
        # Die Box kann oben abgeschnitten sein, weil die Person eine Hand hochhält.
        points = np.zeros((17, 3))
        points[:5] = [(115, 77, .97), (106, 73, .90), (125, 73, .9), (98, 76, .9), (138, 76, .85)]
        person = dict(self.person, box=[24, -12, 208, 190], kpts=points)
        self.frame[43:62, 96:140] = 220
        self.assertEqual(white_cap_evidence(self.frame, person), 2)
        self.assertEqual(white_cap_evidence(self.frame, dict(person, kpts=None)), 0)
        # Nahaufnahme: Mützenschirm am Bildrand, Gesicht immer noch klar im Bild.
        self.frame[:] = 38
        points[:5, 1] -= 50
        self.frame[:17, 99:134] = 220
        self.assertEqual(white_cap_evidence(self.frame, person), 2)
        points[1:5, 2] = .2
        self.assertEqual(white_cap_evidence(self.frame, person), 0)
        points[:5, 2] = .9
        points[:5, 1] = 4  # Augen und Nase fast am Rand, kein verlässlicher Scheitel sichtbar
        self.assertEqual(white_cap_evidence(self.frame, person), 0)

    def test_side_clipped_glare_needs_a_face_but_visible_cap_can_match(self):
        points = np.zeros((17, 3))
        points[:5] = [(13, 67, .9), (9, 64, .9), (17, 64, .9), (1, 66, .7), (25, 65, .9)]
        for side in ("left", "right"):
            with self.subTest(side=side):
                frame = self.frame.copy()
                frame[32:54, 48:91] = 224  # Glanz auf einem Gerät in der Mitte der angeschnittenen Box
                face = points.copy()
                box = [0, 30, 140, 190]
                if side == "right":
                    frame = np.ascontiguousarray(frame[:, ::-1])
                    face[:, 0] = frame.shape[1] - 1 - face[:, 0]
                    box = [frame.shape[1] - 140, 30, frame.shape[1], 190]
                person = dict(self.person, box=box)
                self.assertEqual(white_cap_evidence(frame, person), 0)
                weak_face = face.copy()
                weak_face[:, 2] = .15
                self.assertEqual(white_cap_evidence(frame, dict(person, kpts=weak_face)), 0)
                # Dieselbe Box, jetzt liegen Gesicht und ein ausreichend großer Mützenausschnitt am Rand.
                frame[:] = 38
                edge = slice(0, 34) if side == "left" else slice(-34, None)
                frame[32:54, edge] = 224
                self.assertEqual(white_cap_evidence(frame, dict(person, kpts=face)), 2)
