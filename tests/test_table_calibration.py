import json
import tempfile
import threading
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from table_calibration import CORNER_NAMES, TABLE_MARKS, RadialLens, TableCalibration, draft_from_record, record_from_auto, record_from_draft


SIZE = (640, 480)
RAW = [[555, 65], [580, 400], [68, 420], [100, 88]]


def manual(**changes):
    draft = draft_from_record({}, SIZE)
    draft.update(raw_pixels=RAW)
    draft.update(changes)
    return record_from_draft({}, draft, SIZE)


class TableCameraTests(unittest.TestCase):
    def test_preview_keeps_measured_tcp_when_table_or_elbow_is_unknown(self):
        from calibration_web import preview
        record = manual()
        record.update(pick_offset_mm=[0, 0], grip_side_mm=0, grab_table_mm=12)
        tcp = (220, 0, 100)
        result = preview(record, SIZE, {}, tcp)
        self.assertIsNone(result["z_table_mm"])
        self.assertEqual(result["arm"]["xyz_mm"], list(tcp))
        self.assertEqual(len(result["arm"]["elbow_mm"]), 3)
        self.assertIsNone(result["arm"]["height_mm"])
        record["z_table_mm"] = -90
        outside = preview(record, SIZE, {}, (700, 0, 0))
        self.assertEqual(outside["arm"]["xyz_mm"], [700, 0, 0])
        self.assertIsNone(outside["arm"]["elbow_mm"])
        self.assertEqual(outside["arm"]["height_mm"], 90)
        offline = preview(record, SIZE, {})
        self.assertEqual(offline["z_table_mm"], -90)
        self.assertIsNone(offline["arm"])

    def test_new_and_existing_mirror_defaults(self):
        for empty in ({}, {"arm_workspace": {"zones": []}}, {"grip_side_mm": 4.5}):
            draft = draft_from_record(empty, SIZE)
            self.assertEqual((draft["mirror_x"], draft["mirror_y"]), (True, True))
            self.assertEqual((draft["table_length_mm"], draft["table_width_mm"]), (230, 300))
        old = manual()
        del old["table_camera"]
        draft = draft_from_record(old, SIZE)
        self.assertEqual((draft["mirror_x"], draft["mirror_y"]), (False, False))
        self.assertFalse(record_from_draft(old, draft, SIZE)["table_camera"]["mirror_x"])

    def test_v1_profile_and_old_editor_payload_keep_correspondence_and_floor_gap(self):
        arm = [[390, -120, -87], [150, -50, -91], [192, 94, -89], [432, 24, -86]]
        record = manual(arm_mm=arm, curvature=.12, mirror_x=False, mirror_y=True)
        original_h = deepcopy(record["H"])
        for key in ("pixels", "arm_mm"):
            record[key] = [record[key][i] for i in (0, 3, 2, 1)]
        old = record["table_camera"]
        for key in ("version", "table_length_mm", "table_width_mm", "camera_gap_m"):
            del old[key]
        for key in ("raw_pixels", "arm_mm"):
            old[key] = [old[key][i] for i in (0, 3, 2, 1)]
        old.update(camera_height_m=1.27, table_height_m=.72)
        before = deepcopy(record)
        draft = draft_from_record(record, SIZE)
        self.assertEqual(record, before)
        self.assertEqual(draft["arm_mm"], arm)
        self.assertEqual(draft["raw_pixels"], RAW)
        self.assertEqual((draft["table_length_mm"], draft["table_width_mm"]), (250, 150))
        for payload in (draft, old, {**old, "version": 1}):
            migrated = record_from_draft(record, payload, SIZE)
            self.assertEqual(migrated["H"], original_h)
            self.assertEqual(migrated["table_camera"]["version"], 2)
            self.assertEqual(migrated["arm_mm"], arm)
            self.assertEqual(migrated["table_camera"]["raw_pixels"], RAW)
            self.assertEqual(migrated["table_camera"]["mirror_y"], True)
            self.assertEqual(migrated["table_camera"]["mirror_x"], False)
            self.assertAlmostEqual(TableCalibration(migrated).camera_gap_m, .55)
            np.testing.assert_allclose(TableCalibration(migrated).raw_to_arm(RAW), np.array(arm)[:, :2]/1000, atol=1e-7)
        for floor in (1.27, 1.4):
            old["table_height_m"] = floor
            plane = record_from_draft(record, old, SIZE)
            self.assertIsNone(TableCalibration(plane).camera_gap_m)
            self.assertEqual(plane["H"], original_h)

    def test_dimensions_resize_skewed_edges_and_respect_new_measurements(self):
        arm = [[375, -106, -17], [105, -112, -21], [122, 160, -15], [359, 203, -15]]
        saved = manual(arm_mm=arm)
        saved["z_table_mm"] = -20.5
        draft = draft_from_record(saved, SIZE)
        draft["table_length_mm"] *= 1.5
        draft["table_width_mm"] *= .8
        resized = record_from_draft(saved, draft, SIZE)
        xy = np.array(arm)[:, :2]
        basis = xy[[1, 3]] - xy[0]
        expected = xy[0] + np.linalg.solve(basis.T, (xy - xy[0]).T).T @ (np.array([[1.5], [.8]]) * basis)
        np.testing.assert_allclose(np.array(resized["arm_mm"])[:, :2], expected)
        self.assertEqual([p[2] for p in resized["arm_mm"]], [p[2] for p in arm])
        self.assertEqual(resized["z_table_mm"], -20.5)
        both = record_from_draft(saved, {**draft, "arm_mm": resized["arm_mm"]}, SIZE)
        np.testing.assert_allclose(both["H"], resized["H"])
        self.assertEqual(both["arm_mm"], resized["arm_mm"])
        draft["arm_mm"][1][0] -= 33
        measured = record_from_draft(saved, draft, SIZE)
        self.assertEqual(measured["arm_mm"], draft["arm_mm"])
        self.assertAlmostEqual(measured["table_camera"]["table_length_mm"],
                               np.linalg.norm(np.array(draft["arm_mm"][1])[:2] - xy[0]))

    def test_cli_measures_clockwise_in_arm_coordinates(self):
        import vision
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calib.json"
            frame = np.zeros((480, 640, 3), np.uint8)
            frame[10, 20] = [10, 20, 30]
            clicks = iter([[SIZE[0] - 1 - u, SIZE[1] - 1 - v] for u, v in RAW])  # neue Anzeige spiegelt beide Achsen
            labels = []
            def register(window, callback):
                def click(_):
                    u, v = next(clicks)
                    callback(cv2.EVENT_LBUTTONDOWN, u, v, 0, None)
                    return 0
                wait.side_effect = click
            with patch.object(vision, "CALIB", str(path)), patch.object(vision, "open_source", return_value=lambda: frame), \
                    patch.object(cv2, "namedWindow"), patch.object(cv2, "imshow") as show, patch.object(cv2, "waitKey") as wait, \
                    patch.object(cv2, "setMouseCallback", side_effect=register), \
                    patch.object(cv2, "putText", side_effect=lambda img, text, *args: labels.append(text)):
                vision.calib([])
            np.testing.assert_equal(show.call_args_list[0].args[1][469, 619], [10, 20, 30])
            self.assertEqual(len(labels), 4)
            self.assertEqual(CORNER_NAMES, ("oben rechts", "unten rechts", "unten links", "oben links"))
            for label, corner in zip(labels, CORNER_NAMES):
                self.assertIn(corner, label)
            record = json.loads(path.read_text())
            self.assertEqual(record["arm_mm"], [[350,-150], [120,-150], [120,150], [350,150]])
            np.testing.assert_allclose(TableCalibration(record).raw_to_arm(RAW), TABLE_MARKS, atol=1e-7)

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

    def test_direct_camera_gap_and_center_for_missing_coordinate(self):
        model = TableCalibration.from_record(manual(camera_x_m=0.10, camera_gap_m=.6))
        ground = np.array([0.3, -0.08])
        px = model.arm_to_raw(ground)
        elevated = model.raw_to_arm(px, height_m=0.15)
        np.testing.assert_allclose(model.camera_xy_m, (0.10, 0.0), atol=1e-9)
        np.testing.assert_allclose(elevated, (0.25, -0.06), atol=1e-8)
        np.testing.assert_allclose(model.arm_to_raw(elevated, 0.15), px, atol=1e-6)
        incomplete = TableCalibration.from_record(manual(camera_gap_m=None))
        np.testing.assert_allclose(incomplete.raw_to_arm(RAW), TABLE_MARKS, atol=1e-7)
        with self.assertRaises(ValueError):
            incomplete.raw_to_arm(RAW, height_m=0.1)
        with self.assertRaises(ValueError):
            model.arm_to_raw(ground, height_m=0.6)

    def test_legacy_manual_uses_custom_arm_positions_and_retains_gripper_tuning(self):
        arm = [[375, -106, -17], [105, -112, -21], [122, 160, -15], [359, 203, -15]]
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
        old = manual(curvature=-0.22, camera_gap_m=.6, camera_y_m=-0.025)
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

    def test_auto_worker_fits_corrected_points_in_current_sensor_resolution(self):
        import real_robot
        import vision
        size = (320, 240)  # Sensor liefert nach einem Moduswechsel halb so viele Pixel wie beim manuellen Einmessen.
        old = manual(curvature=.27, camera_gap_m=.6)
        old["z_table_mm"] = -20.
        lens = RadialLens(size, .27)
        robot = Mock(_arm_lock=threading.Lock())
        robot.arm_dev.settle.return_value = ((240, 20, 5), .01)
        robot.table_raw_frame.return_value = np.zeros((size[1], size[0], 3), np.uint8)
        samples = []

        def locate_jaw(*images):
            x, y = robot.arm_dev.move.call_args.args[:2]
            raw = lens.raw([160 - y, 350 - x])
            samples.append((raw, [x, y]))
            return tuple(raw)

        fit = vision.fit_table_jaw
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "calib.json"
            path.write_text(json.dumps(old), encoding="utf-8")
            with patch.object(vision, "CALIB", str(path)), patch.object(real_robot, "log"), \
                    patch.dict(real_robot.ARMCAL, clear=True), patch.object(real_robot.AUTOCAL_STOP, "wait", return_value=False), \
                    patch.object(vision, "jaw_pixel", side_effect=locate_jaw), \
                    patch.object(vision, "fit_table_jaw", side_effect=lambda px, xy: fit(px, xy, search=0)), \
                    patch.object(real_robot, "apply_calibration") as save:
                real_robot.autocal(robot)
                save.assert_called_once()
            updated = save.call_args.args[1]
        self.assertEqual(updated["table_camera"]["image_size"], list(size))
        self.assertIsNone(updated["pixels"])
        robot.table_source.assert_not_called()
        model = TableCalibration(updated)
        for raw, xy_mm in samples:
            np.testing.assert_allclose(model.raw_to_arm(raw, .025) * 1000, xy_mm, atol=.001)

    def test_v1_auto_reuses_original_jaw_fit_across_gap_migration_and_clearing(self):
        used = [[x, y, -16] for x in (160, 240, 320) for y in (-100, 0, 100)]
        fitted = [[0, -.0007, .4], [-.0005, 0, .16], [0, 0, 1]]
        old = record_from_auto(manual(camera_gap_m=.5), fitted, used, SIZE)
        profile = old["table_camera"]
        for key in ("version", "table_length_mm", "table_width_mm", "camera_gap_m", "arm_mm"):
            del profile[key]
        profile.update(camera_height_m=1.3, table_height_m=.8)
        migrated = record_from_draft(old, draft_from_record(old, SIZE), SIZE)
        np.testing.assert_allclose(migrated["H"], old["H"])
        self.assertEqual(migrated["arm_mm"], used)
        for gap in (None, .4):
            draft = draft_from_record(migrated, SIZE)
            draft["camera_gap_m"] = gap
            migrated = record_from_draft(migrated, draft, SIZE)
            self.assertEqual(migrated["table_camera"]["auto_fit"]["H"], fitted)
            self.assertIsNone(migrated["pixels"])
            if gap is None:
                np.testing.assert_allclose(migrated["H"], fitted)
            else:
                np.testing.assert_allclose(TableCalibration(migrated).table_point([320, 200], .025), [.26, 0], atol=1e-8)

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

    def test_auto_measurement_with_camera_gap_added_later(self):
        used = [[x, y, -16] for x in (160, 240, 320) for y in (-100, 0, 100)]
        fitted = [[0, -0.0007, 0.40], [-0.0005, 0, 0.16], [0, 0, 1]]
        # Sowohl originale Altdateien als auch heutige Fahrten ohne bekannte Kamerahöhe.
        for auto in ({"H": fitted, "pixels": None, "auto": True, "arm_mm": used},
                     record_from_auto({}, fitted, used, SIZE)):
            for gap, camera_x in ((0.6, 0.13), (0.25, 0.27)):
                draft = draft_from_record(auto, SIZE)
                draft.update(camera_gap_m=gap, camera_x_m=camera_x)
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
            {"camera_gap_m": float("nan")}, {"camera_gap_m": -.2}, {"camera_gap_m": 0},
            {"table_length_mm": 0}, {"table_width_mm": float("inf")}, {"version": 3},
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
