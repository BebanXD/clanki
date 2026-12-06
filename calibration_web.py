"""Daten für das Einmessmenü. Längen im Arm-System, Bedienwerte am Greifer in mm."""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import threading

import numpy as np

from arm_workspace import elbow_position
from table_calibration import TableCalibration, draft_from_record, record_from_draft


LOCK = threading.RLock()


class CalibrationConflict(ValueError):
    """Der Entwurf passt nicht mehr zur gespeicherten Einmessung."""


WORKSPACE_FIELDS = ("arm_workspace", "grasp_settings")


def section_revision(data):
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def camera_revision(record):
    return section_revision({key: value for key, value in record.items() if key not in WORKSPACE_FIELDS})


def grasp_settings(record):
    from vision import GRIP_MAX_MM, MAX_SKEW
    values = record.get("grasp_settings", {})
    if not isinstance(values, dict):
        raise ValueError("Greifereinstellungen müssen Zahlen für Öffnung und Schräglage enthalten.")
    width = finite(values.get("max_opening_mm", GRIP_MAX_MM))
    angle = finite(values.get("max_skew_deg", math.degrees(MAX_SKEW)))
    if not 0 < width <= 300 or not 0 <= angle <= 90:
        raise ValueError("Öffnungsweite muss über 0 bis 300 mm, Schräglage zwischen 0 und 90 Grad liegen.")
    return {"max_opening_mm": width, "max_skew_deg": angle}


def workspace_state(record):
    from arm_workspace import Workspace
    settings = {"arm_workspace": Workspace.from_record(record).as_dict(), "grasp_settings": grasp_settings(record)}
    return {**settings, "revision": section_revision(settings)}


def read_record(path):
    try:
        content = Path(path).read_bytes()
    except FileNotFoundError:
        content = b""
    return json.loads(content) if content else {}, hashlib.sha256(content).hexdigest()


def write_record(path, record):
    # Die laufende Erkennung und andere Browser sollen nur vollständige Profile sehen.
    path = Path(path)
    temp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with temp as f:
            json.dump(record, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def state(record, revision, size, mechanics):
    draft = draft_from_record(record, size)
    draft.update({key: record.get(key, default) for key, default in mechanics.items()})
    return {"draft": draft, "revision": revision, "calibrated": record.get("H") is not None,
            "z_table_mm": record.get("z_table_mm")}


def finite(value):
    if isinstance(value, bool):
        raise ValueError("Bitte einen endlichen Zahlenwert eingeben.")
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError) as err:
        raise ValueError("Bitte einen endlichen Zahlenwert eingeben.") from err
    if not math.isfinite(number):
        raise ValueError("Bitte einen endlichen Zahlenwert eingeben.")
    return number


def build_record(old, draft, size):
    if not isinstance(draft, dict):
        raise ValueError("Kalibrierentwurf fehlt.")
    offset = draft.get("pick_offset_mm")
    if not isinstance(offset, list) or len(offset) != 2:
        raise ValueError("Greifversatz X und Y in mm eingeben.")
    new = record_from_draft(old, draft, size)
    new.update(pick_offset_mm=[finite(v) for v in offset], grip_side_mm=finite(draft.get("grip_side_mm")),
               grab_table_mm=finite(draft.get("grab_table_mm")))
    return new


def grip_target(xy, offset, side, along=0.0):
    theta = math.atan2(xy[1], xy[0])
    sin_theta, cos_theta = math.sin(theta), math.cos(theta)
    return [xy[0] + offset[0] - side * sin_theta + along * cos_theta,
            xy[1] + offset[1] + side * cos_theta + along * sin_theta]


def table_grid(model, corners):
    """Rechtwinkliges Tischgitter ab Schraube 1. Für die Kamera zurück in Arm-mm umrechnen."""
    origin = corners[0]
    x_axis = corners[1] - origin
    x_axis = x_axis / np.linalg.norm(x_axis)
    axes = np.array([x_axis, [x_axis[1], -x_axis[0]]])
    local = (corners - origin) @ axes.T
    lo, hi = local.min(axis=0), local.max(axis=0)
    grid = []
    for dim, axis in enumerate("xy"):
        spacing = max(hi[dim] - lo[dim], 1) / 5
        unit = 10 ** math.floor(math.log10(spacing))
        step = next(s * unit for s in (1, 2, 5, 10) if s * unit >= spacing)
        for i in range(math.ceil(lo[dim] / step - 1e-10), math.floor(hi[dim] / step + 1e-10) + 1):
            value = i * step
            # Die vier gemessenen Marken dürfen leicht vom Rechteck abweichen.
            crossings = []
            for a, b in zip(local, np.roll(local, -1, axis=0)):
                if abs(a[dim] - value) < 1e-8:
                    crossings.append(a[1 - dim])
                if min(a[dim], b[dim]) < value < max(a[dim], b[dim]):
                    fraction = (value - a[dim]) / (b[dim] - a[dim])
                    crossings.append(a[1 - dim] + fraction * (b[1 - dim] - a[1 - dim]))
            if len(crossings) < 2 or max(crossings) - min(crossings) < 1e-8:
                continue
            ends = np.empty((2, 2))
            ends[:, dim] = value
            ends[:, 1 - dim] = min(crossings), max(crossings)
            arm_ends = origin + ends @ axes
            pixels = model.arm_to_raw(np.linspace(*arm_ends, 33) / 1000)
            grid.append({"axis": axis, "value_mm": value, "xy_mm": arm_ends.tolist(),
                         "pixels": pixels.tolist()})
    return {"origin_mm": origin.tolist(), "x_axis": axes[0].tolist(), "y_axis": axes[1].tolist()}, grid


def preview(record, size, payload, arm_pos=None):
    """Gitter und Greifziel aus demselben Kameramodell wie die Werkzeugerkennung."""
    model = TableCalibration.from_record(record)
    references = draft_from_record(record, size)
    corners = np.asarray([p[:2] for p in references["arm_mm"]], dtype=float)
    frame, grid = table_grid(model, corners)

    height = finite(payload.get("probe_height_mm", 0))
    pixel = payload.get("probe_pixel")
    if pixel is None:
        xy = corners.mean(axis=0)
        pixel = model.arm_to_raw(xy / 1000, height / 1000).tolist()
    else:
        if not isinstance(pixel, list) or len(pixel) != 2:
            raise ValueError("Prüfpunkt im Kamerabild anklicken.")
        pixel = [finite(p) for p in pixel]
        if any(p < 0 or p >= limit for p, limit in zip(pixel, size)):
            raise ValueError("Prüfpunkt liegt außerhalb des Kamerabildes.")
        xy = model.raw_to_arm(pixel, height / 1000) * 1000
    grip = grip_target(xy, record["pick_offset_mm"], record["grip_side_mm"], record.get("grip_along_mm", 0.0))
    outline = [model.arm_to_raw(np.linspace(a, b, 33) / 1000).tolist()
               for a, b in zip(corners, np.roll(corners, -1, axis=0))]
    from roarm import TABLE_CLEAR
    grip_height = max(TABLE_CLEAR, record["grab_table_mm"])
    gap = model.camera_gap_m
    project_at = grip_height if gap is not None and 0 <= grip_height < 1000 * gap - 1e-8 else 0
    z_table = record.get("z_table_mm")
    result = {"table_frame": frame, "z_table_mm": z_table, "grid": grid, "outline": outline, "raw_corners": references["raw_pixels"],
              "arm_corners_mm": references["arm_mm"],
              "camera_xy_mm": (np.asarray(model.camera_xy_m) * 1000).tolist(),
              "probe": {"pixel": pixel, "xy_mm": xy.tolist(), "height_mm": height, "grip_mm": grip,
                        "grip_height_mm": grip_height, "grip_projected_height_mm": project_at,
                        "grip_pixel": model.arm_to_raw(np.asarray(grip) / 1000, project_at / 1000).tolist()},
              "arm": None}
    if arm_pos is not None:
        height_arm = arm_pos[2] - z_table if z_table is not None else None
        pixel = None
        if height_arm is not None:
            try:
                pixel = model.arm_to_raw(np.asarray(arm_pos[:2]) / 1000, height_arm / 1000).tolist()
            except ValueError:
                pass  # Gemessene Arm-XY bleiben auch ohne Höhenprojektion im Grundriss sichtbar.
        result["arm"] = {"xy_mm": list(arm_pos[:2]), "xyz_mm": list(arm_pos[:3]), "elbow_mm": elbow_position(arm_pos),
                         "height_mm": height_arm, "pixel": pixel}
    return result
