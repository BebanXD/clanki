import unittest

import cv2
import numpy as np

from table_calibration import TABLE_MARKS, TableCalibration, draft_from_record, record_from_auto, record_from_draft


SIZE = (640, 480)
RAW = [[555, 65], [100, 88], [68, 420], [580, 400]]


def manual(**changes):
    draft = draft_from_record({}, SIZE)
    draft.update(raw_pixels=RAW)
    draft.update(changes)
    return record_from_draft({}, draft, SIZE)


class TableCameraTests(unittest.TestCase):
    def test_corner_order_survives_reversed_sensor_and_display_axes(self):
        for mx in (False, True):
            for my in (False, True):
                with self.subTest(mx=mx, my=my):
                    raw = [[639-u if mx else u, 479-v if my else v] for u, v in RAW]
                    record = manual(raw_pixels=raw, curvature=0.25, mirror_x=not mx, mirror_y=my)
                    model = TableCalibration.from_record(record)
                    np.testing.assert_allclose(model.raw_to_arm(raw), TABLE_MARKS, atol=1e-7)
                    np.testing.assert_allclose(model.arm_to_raw(TABLE_MARKS), raw, atol=5e-5)
                    np.testing.assert_allclose(model.table_point(model.roi), TABLE_MARKS, atol=1e-7)

    def test_same_lens_model_for_frame_overlay_and_pickup(self):
        for k in (-0.3, 0, 0.3):
            model = TableCalibration.from_record(manual(curvature=k))
            samples = [[20, 20], [99, 410], [320, 240], [610, 30], [639, 479]]
            np.testing.assert_allclose(model.arm_to_raw(model.raw_to_arm(samples)), samples, atol=1e-4)
            raw = np.zeros((480, 640), dtype=np.uint8)
            cv2.circle(raw, (82, 360), 4, 255, -1)
            corrected = model.rectify(raw)
            yy, xx = np.where(corrected > 100)
            got = model.table_point((xx.mean(), yy.mean()))
            np.testing.assert_allclose(got, model.raw_to_arm([82, 360]), atol=0.0007)
            if k == 0:
                self.assertIs(corrected, raw)

    def test_height_uses_floor_datums_and_center_for_missing_coordinate(self):
        model = TableCalibration.from_record(manual(camera_x_m=0.10, camera_height_m=1.5, table_height_m=0.9))
        ground = np.array([0.3, -0.08])
        px = model.arm_to_raw(ground)
        elevated = model.raw_to_arm(px, height_m=0.15)
        np.testing.assert_allclose(model.camera_xy_m, (0.10, 0.0), atol=1e-9)
        np.testing.assert_allclose(elevated, (0.25, -0.06), atol=1e-8)
        np.testing.assert_allclose(model.arm_to_raw(elevated, 0.15), px, atol=1e-6)
        incomplete = TableCalibration.from_record(manual(camera_height_m=1.5))
        np.testing.assert_allclose(incomplete.raw_to_arm(RAW), TABLE_MARKS, atol=1e-7)
        with self.assertRaises(ValueError):
            incomplete.raw_to_arm(RAW, height_m=0.1)
        with self.assertRaises(ValueError):
            model.arm_to_raw(ground, height_m=0.6)

    def test_legacy_manual_uses_custom_arm_positions_and_retains_gripper_tuning(self):
        arm = [[375, -106, -17], [359, 203, -15], [122, 160, -15], [105, -112, -21]]
        saved = manual(arm_mm=arm)
        order = [1, 0, 3, 2]
        legacy = {"H": saved["H"], "pixels": [RAW[i] for i in order], "arm_mm": [arm[i] for i in order],
                  "pick_offset_mm": [-1, 8], "z_table_mm": -20}
        draft = draft_from_record(legacy, SIZE)
        self.assertEqual(draft["arm_mm"], arm)
        self.assertEqual(draft["raw_pixels"], RAW)
        draft["mirror_x"] = True
        migrated = record_from_draft(legacy, draft, SIZE)
        self.assertEqual(migrated["H"], legacy["H"])
        self.assertEqual(migrated["pick_offset_mm"], [-1, 8])
        self.assertEqual(migrated["z_table_mm"], -20)
        self.assertEqual(migrated["pixels"], RAW)
        np.testing.assert_allclose(TableCalibration.from_record(migrated).raw_to_arm(RAW),
                                   np.asarray(arm)[:, :2] / 1000, atol=1e-7)

    def test_auto_retains_curve_generates_fresh_refs_and_corrects_measurement_height(self):
        old = manual(curvature=-0.22, camera_height_m=1.6, table_height_m=1.0, camera_y_m=-0.025)
        used = [[x, y, -16] for x in (160, 240, 320) for y in (-100, 0, 100)]
        fitted = np.array([[0, -0.0007, 0.40], [-0.0005, 0, 0.16], [0, 0, 1]])
        auto = record_from_auto(old, fitted, used, SIZE, observation_height_m=0.05)
        model = TableCalibration.from_record(auto)
        self.assertIsNone(model.roi)
        self.assertEqual(model.lens.k, -0.22)
        np.testing.assert_allclose(model.table_point([320, 200], 0.05), [0.26, 0.0], atol=1e-8)
        draft = draft_from_record(auto, SIZE)
        self.assertEqual(draft["reference_source"], "auto")
        self.assertFalse(np.allclose(draft["raw_pixels"], RAW))
        draft["mirror_y"] = True
        again = record_from_draft(auto, draft, SIZE)
        self.assertEqual(again["H"], auto["H"])
        self.assertEqual(again["arm_mm"], used)
        self.assertIsNone(again["pixels"])

    def test_legacy_auto_without_saved_raw_points_keeps_roi_open(self):
        old = manual()
        legacy = {"H": old["H"], "pixels": None, "auto": True,
                  "arm_mm": [[x, y, -9] for x in (170, 270) for y in (-80, 0, 80)]}
        draft = draft_from_record(legacy, SIZE)
        model = TableCalibration.from_record(legacy)
        np.testing.assert_allclose(model.raw_to_arm(draft["raw_pixels"]), np.array(draft["arm_mm"]) / 1000)
        migrated = record_from_draft(legacy, draft, SIZE)
        self.assertTrue(migrated["auto"])
        self.assertIsNone(migrated["pixels"])
        self.assertEqual(migrated["H"], legacy["H"])

    def test_auto_measurement_with_floor_heights_added_later(self):
        used = [[x, y, -16] for x in (160, 240, 320) for y in (-100, 0, 100)]
        fitted = [[0, -0.0007, 0.40], [-0.0005, 0, 0.16], [0, 0, 1]]
        # Sowohl originale Altdateien als auch heutige Fahrten ohne bekannte Kamerahöhe.
        for auto in ({"H": fitted, "pixels": None, "auto": True, "arm_mm": used},
                     record_from_auto({}, fitted, used, SIZE)):
            for gap, camera_x in ((0.6, 0.13), (0.25, 0.27)):
                draft = draft_from_record(auto, SIZE)
                draft.update(camera_height_m=gap + 0.9, table_height_m=0.9, camera_x_m=camera_x)
                updated = record_from_draft(auto, draft, SIZE)
                model = TableCalibration.from_record(updated)
                jaw_xy = np.array([0.26, 0.0])
                floor_xy = model.camera_xy_m + (jaw_xy - model.camera_xy_m) / (1 - 0.025 / gap)
                np.testing.assert_allclose(model.table_point([320, 200]), floor_xy, atol=1e-10)
                np.testing.assert_allclose(model.table_point([320, 200], 0.025), jaw_xy, atol=1e-10)
                refs = draft_from_record(updated, SIZE)
                np.testing.assert_allclose(model.raw_to_arm(refs["raw_pixels"]), np.array(refs["arm_mm"]) / 1000)
                self.assertIsNone(updated["pixels"])
                self.assertNotEqual(refs["raw_pixels"], draft["raw_pixels"])
                auto = updated
            changed = draft_from_record(auto, SIZE)
            changed["raw_pixels"][0][0] -= 2
            explicit = record_from_draft(auto, changed, SIZE)
            self.assertFalse(explicit["auto"])
            self.assertNotIn("auto_fit", explicit["table_camera"])
            np.testing.assert_allclose(TableCalibration.from_record(explicit).raw_to_arm(changed["raw_pixels"]),
                                       np.asarray(changed["arm_mm"]) / 1000, atol=1e-7)

    def test_invalid_inputs_and_size_change(self):
        bad = [
            {"raw_pixels": RAW[:2]}, {"raw_pixels": [RAW[i] for i in (0, 2, 1, 3)]},
            {"raw_pixels": [*RAW[:3], [640, 20]]}, {"curvature": -0.34},
            {"camera_height_m": float("nan")}, {"camera_height_m": 0.5, "table_height_m": 0.8},
        ]
        for change in bad:
            with self.subTest(change=change), self.assertRaises(ValueError):
                manual(**change)
        old = manual(curvature=0.18)
        draft = draft_from_record(old, (320, 240))
        np.testing.assert_allclose(draft["raw_pixels"], (np.array(RAW) + 0.5) / 2 - 0.5)
        small = TableCalibration.from_record(record_from_draft(old, draft, (320, 240)))
        np.testing.assert_allclose(small.raw_to_arm(draft["raw_pixels"]), TABLE_MARKS, atol=1e-7)
        self.assertEqual(draft_from_record(old, (320, 180))["raw_pixels"], [None]*4)
        with self.assertRaises(ValueError):
            TableCalibration.from_record(old).rectify(np.zeros((180, 320), np.uint8))


if __name__ == "__main__":
    unittest.main()
