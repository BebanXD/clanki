"""Tischkamera. Rohpixel → radiale Entzerrung → Tischpunkt in Arm-x/y (m).

Bildspiegelungen liegen ausschließlich in der Anzeige. Die vier physischen
Referenzen folgen vom Arm aus dem Rand: oben rechts, oben links, unten links,
unten rechts. Arm-x zeigt vorwärts, Arm-y nach links.
"""
import math
from copy import deepcopy

import cv2
import numpy as np


TABLE_MARKS = [(0.35, -0.15), (0.35, 0.15), (0.12, 0.15), (0.12, -0.15)]
CAMERA_FIELDS = ("camera_x_m", "camera_y_m", "camera_height_m", "table_height_m")
MAX_CURVATURE = 0.3  # Kalibrierknopf: bei |k| <= 0,3 bleibt die radiale Abbildung bis zur Bildecke umkehrbar
LEGACY_JAW_HEIGHT_M = 0.025  # bisherige automatische Einmessfahrt, 25 mm über Tisch


def _size(value):
    if not isinstance(value, (tuple, list)) or len(value) != 2 or any(
        type(n) is not int or n < 2 for n in value
    ):
        raise ValueError("Bildgröße muss als Breite und Höhe in Pixeln vorliegen.")
    return tuple(value)


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} muss eine endliche Zahl sein.")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} ist zu groß.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} muss eine endliche Zahl sein.")
    return number


def _points(values, name, lengths):
    if not isinstance(values, (tuple, list)) or len(values) != 4:
        raise ValueError(f"Vier {name} erforderlich.")
    result = []
    for i, point in enumerate(values, 1):
        if not isinstance(point, (tuple, list)) or len(point) not in lengths:
            raise ValueError(f"{name}, Ecke {i}: Koordinaten fehlen.")
        result.append([_number(n, name) for n in point])
    return result


def _convex(points, name):
    if np.max(np.abs(points)) > np.finfo(np.float32).max:
        raise ValueError(f"{name}: Koordinaten zu groß.")
    xy = np.float32(points)
    if not cv2.isContourConvex(xy) or cv2.contourArea(xy) < 1:
        raise ValueError(f"{name}: Vier getrennte Ecken in umlaufender Reihenfolge angeben.")


def _same_view(a, b):
    return a[0] * b[1] == b[0] * a[1]


def _project(matrix, xy):
    pts = np.asarray(xy, dtype=float)
    if pts.ndim == 0 or pts.shape[-1] != 2 or not np.isfinite(pts).all():
        raise ValueError("Endliche x/y-Koordinaten erforderlich.")
    scale = pts @ matrix[2, :2] + matrix[2, 2]
    if np.any(np.abs(scale) < 1e-12):
        raise ValueError("Punkt liegt am Horizont der Kameraprojektion.")
    return (pts @ matrix[:2, :2].T + matrix[:2, 2]) / np.expand_dims(scale, -1)


class RadialLens:
    """Ein gemeinsames Modell für Bildkorrektur, Rohklicks und die eingeblendeten Linien."""

    def __init__(self, size, curvature):
        self.size = _size(size)
        self.k = _number(curvature, "Linsenkrümmung")
        if abs(self.k) > MAX_CURVATURE:
            raise ValueError("Linsenkrümmung muss zwischen -0,3 und +0,3 liegen.")
        self.center = (np.array(self.size, dtype=float) - 1) / 2
        self.radius = np.linalg.norm(self.center)
        # Bei positiver Korrektur bleiben auch die äußersten Rohpixel im Ergebnis sichtbar.
        self.zoom = 1 + max(self.k, 0)
        self._r = np.linspace(0, 1, 4097)
        self._u = self._r * (1 + self.k * self._r**2) / self.zoom
        self._maps = None

    def corrected(self, raw):
        offset = np.asarray(raw, dtype=float) - self.center
        rr = np.sum(offset**2, axis=-1, keepdims=True) / self.radius**2
        return self.center + offset * ((1 + self.k * rr) / self.zoom)

    def raw(self, corrected):
        offset = np.asarray(corrected, dtype=float) - self.center
        radius = np.linalg.norm(offset, axis=-1) / self.radius
        dist = np.interp(radius, self._u, self._r)
        # Außerhalb des Sensorbildes linear fortsetzen, damit Linien am Rand sauber abgeschnitten werden.
        dist += np.maximum(radius - self._u[-1], 0) * self.zoom / (1 + 3 * self.k)
        factor = np.divide(dist, radius, out=np.ones_like(radius), where=radius > 0)
        return self.center + offset * np.expand_dims(factor, -1)

    def rectify(self, frame):
        size = (frame.shape[1], frame.shape[0])
        if size != self.size:
            if not _same_view(size, self.size):
                raise ValueError("Seitenverhältnis der Tischkamera geändert. Vier Ecken neu einmessen.")
            frame = cv2.resize(frame, self.size)
        if self.k == 0:
            return frame
        if self._maps is None:
            u, v = np.meshgrid(np.arange(self.size[0]), np.arange(self.size[1]))
            raw = self.raw(np.stack((u, v), axis=-1)).astype(np.float32)
            self._maps = cv2.convertMaps(raw, None, cv2.CV_16SC2)
        return cv2.remap(frame, *self._maps, cv2.INTER_LINEAR)


class TableCalibration:
    def __init__(self, record):
        profile = record.get("table_camera", {})
        self.lens = RadialLens(profile["image_size"], profile.get("curvature", 0)) if profile.get("image_size") else None
        self.H = np.asarray(record["H"], dtype=float) if record.get("H") is not None else None
        self.roi = record.get("pixels")
        self.inverse = np.linalg.inv(self.H) if self.H is not None else None
        corners = profile.get("arm_mm") or record.get("arm_mm")
        center = np.mean([p[:2] for p in corners], axis=0) / 1000 if corners else np.mean(TABLE_MARKS, axis=0)
        self.table_center_m = np.asarray(profile.get("table_center_m", center), dtype=float)
        self.camera_xy_m = np.array([profile.get(k) if profile.get(k) is not None else c
                                     for k, c in zip(CAMERA_FIELDS[:2], self.table_center_m)])
        self.camera_height = profile.get("camera_height_m")
        self.table_height = profile.get("table_height_m")

    @classmethod
    def from_record(cls, record):
        return cls(record)

    def rectify(self, raw_frame):
        return self.lens.rectify(raw_frame) if self.lens else raw_frame

    def _height_scale(self, height_m):
        height_m = _number(height_m, "Höhe über der Tischfläche")
        if height_m == 0:
            return 1.0
        if self.camera_height is None or self.table_height is None:
            raise ValueError("Für Punkte über dem Tisch Kamera- und Tischhöhe über Boden angeben.")
        gap = self.camera_height - self.table_height
        if not 0 <= height_m < gap or math.isclose(height_m, gap, abs_tol=1e-12):
            raise ValueError("Prüfhöhe muss zwischen Tisch und Kamera liegen.")
        return 1 - height_m / gap

    def table_point(self, corrected_xy, height_m=0.0):
        if self.H is None:
            raise ValueError("Tisch noch nicht eingemessen.")
        floor_xy = _project(self.H, corrected_xy)
        if height_m == 0:
            return floor_xy
        return self.camera_xy_m + (floor_xy - self.camera_xy_m) * self._height_scale(height_m)

    def raw_to_arm(self, raw_xy, height_m=0.0):
        corrected = self.lens.corrected(raw_xy) if self.lens else raw_xy
        return self.table_point(corrected, height_m)

    def arm_to_raw(self, arm_xy, height_m=0.0):
        if self.inverse is None:
            raise ValueError("Tisch noch nicht eingemessen.")
        xy = np.asarray(arm_xy, dtype=float)
        plane = self.camera_xy_m + (xy - self.camera_xy_m) / self._height_scale(height_m)
        corrected = _project(self.inverse, plane)
        return self.lens.raw(corrected) if self.lens else corrected


def corner_order(arm_mm):
    """Altdateien können an einer anderen Ecke beginnen oder andersherum umlaufen."""
    xy = np.asarray([p[:2] for p in arm_mm], dtype=float)
    delta = (xy - xy.mean(0)) / np.maximum(np.ptp(xy, axis=0), 1)
    i = int(np.argmax(delta[:, 0] - delta[:, 1]))
    ring = np.argsort(np.arctan2(delta[:, 1], delta[:, 0])).tolist()
    start = ring.index(i)
    return ring[start:] + ring[:start]


def _legacy_refs(record, size):
    arm_mm = record.get("arm_mm")
    pixels = record.get("pixels")
    model = TableCalibration.from_record(record)
    if model.H is None:
        return [None] * 4, [[x * 1000, y * 1000] for x, y in TABLE_MARKS], "default"
    if pixels is not None and len(pixels) == 4:
        if not arm_mm or len(arm_mm) != 4:
            arm_mm = (1000 * _project(model.H, pixels)).tolist()
        order = corner_order(arm_mm)
        raw = model.lens.raw(pixels).tolist() if model.lens else pixels
        return [raw[i] for i in order], [arm_mm[i] for i in order], "manual"
    # Auto-Einmessungen haben keine ROI und keine gespeicherten Rohklicks. Vier virtuelle
    # Anker aus der vorhandenen Abbildung machen das Raster im Editor darstellbar.
    if arm_mm:
        xy = np.asarray([p[:2] for p in arm_mm])
        (x0, y0), (x1, y1) = xy.min(0), xy.max(0)
        refs = [[x1, y0], [x1, y1], [x0, y1], [x0, y0]]
    else:
        refs = [[1000 * x, 1000 * y] for x, y in TABLE_MARKS]
    raw = model.arm_to_raw(np.asarray(refs) / 1000)
    # Virtuelle Ecken außerhalb des Kamerabilds: einen sichtbaren Bildbereich verwenden.
    if np.any(raw < 0) or np.any(raw > np.array(size) - 1):
        w, h = np.array(size) - 1
        raw = np.array([(w*.2, h*.2), (w*.8, h*.2), (w*.8, h*.8), (w*.2, h*.8)])
        refs = (1000 * model.raw_to_arm(raw)).tolist()
        order = corner_order(refs)
        return raw[order].tolist(), [refs[i] for i in order], "auto"
    return raw.tolist(), np.asarray(refs).tolist(), "auto"


def draft_from_record(record, image_size):
    size = _size(image_size)
    saved = record.get("table_camera", {})
    old_size = tuple(saved.get("image_size", size))
    if saved.get("raw_pixels") is not None and saved.get("arm_mm"):
        raw, arm, source = deepcopy(saved["raw_pixels"]), deepcopy(saved["arm_mm"]), saved.get("reference_source", "manual")
    else:
        raw, arm, source = _legacy_refs(record, old_size)
    if old_size != size:
        if _same_view(old_size, size):
            ratio = np.array(size) / old_size
            raw = [((np.asarray(p) + 0.5) * ratio - 0.5).tolist() if p is not None else None for p in raw]
        else:
            raw = [None] * 4
    return {
        "image_size": list(size), "raw_pixels": raw, "arm_mm": arm, "reference_source": source,
        "curvature": saved.get("curvature", 0.0),
        "mirror_x": saved.get("mirror_x", False), "mirror_y": saved.get("mirror_y", False),
        **{key: saved.get(key) for key in CAMERA_FIELDS},
    }


def record_from_draft(previous, draft, image_size):
    size = _size(image_size)
    if _size(draft.get("image_size")) != size:
        raise ValueError("Bildgröße hat sich geändert. Aktuelles Tischbild laden.")
    raw = _points(draft.get("raw_pixels"), "Bildpunkte", (2,))
    arm = _points(draft.get("arm_mm"), "Arm-Messpunkte", (2, 3))
    xy = np.asarray([p[:2] for p in arm])
    if np.any(np.asarray(raw) < 0) or np.any(np.asarray(raw) > np.array(size) - 1):
        raise ValueError("Bildpunkte müssen innerhalb des ursprünglichen Kamerabildes liegen.")
    _convex(raw, "Bildpunkte")
    _convex(xy, "Arm-Messpunkte")
    if xy[:2, 0].mean() <= xy[2:, 0].mean() or xy[[1, 2], 1].mean() <= xy[[0, 3], 1].mean():
        raise ValueError("Reihenfolge vom Arm: oben rechts, oben links, unten links, unten rechts.")
    profile = {"image_size": list(size), "raw_pixels": raw, "arm_mm": arm}
    for key in ("mirror_x", "mirror_y"):
        if not isinstance(draft.get(key, False), bool):
            raise ValueError("Spiegelung muss ein- oder ausgeschaltet sein.")
        profile[key] = draft.get(key, False)
    for key in CAMERA_FIELDS:
        profile[key] = None if draft.get(key) is None else _number(draft[key], key)
    cam, table = profile["camera_height_m"], profile["table_height_m"]
    if (cam is not None and cam <= 0) or (table is not None and table < 0):
        raise ValueError("Kamerahöhe muss positiv sein, Tischhöhe darf bei null beginnen.")
    if cam is not None and table is not None and cam <= table:
        raise ValueError("Die Kamera muss über der Tischfläche liegen.")
    lens = RadialLens(size, draft.get("curvature", 0))
    profile["curvature"] = lens.k
    old = draft_from_record(previous, size)
    same = old["raw_pixels"] == raw and [p[:2] for p in old["arm_mm"]] == xy.tolist()
    same_size = previous.get("table_camera", {}).get("image_size", list(size)) == list(size)
    virtual = same and old["reference_source"] == "auto" and arm == old["arm_mm"]
    profile["reference_source"] = "auto" if virtual else "manual"
    if virtual:
        # Ohne neue Eckmessungen gilt weiter die originale Messfahrt. Sie bleibt
        # in der Backenebene gespeichert, auch wenn erst später Kameramaße hinzukommen.
        original = previous.get("table_camera", {})
        source = original.get("auto_fit") or {
            "H": previous["H"], "height_m": LEGACY_JAW_HEIGHT_M,
            "image_size": original.get("image_size", list(size)), "curvature": original.get("curvature", 0.0),
        }
        return _auto_record(previous, profile, source, previous.get("arm_mm") or arm)
    record = dict(previous, table_camera=profile)
    corrected = lens.corrected(raw)
    if previous.get("H") is None or not (same and same_size and old["curvature"] == lens.k):
        _convex(corrected, "Entzerrte Bildpunkte")
        H, _ = cv2.findHomography(corrected, xy / 1000)
        if H is None or not np.isfinite(H).all() or np.linalg.matrix_rank(H) < 3:
            raise ValueError("Keine eindeutige Tischabbildung möglich.")
        record["H"] = H.tolist()
    record.update(arm_mm=arm, pixels=corrected.tolist(), auto=False)
    if (arm != old["arm_mm"] or record.get("z_table_mm") is None) and all(len(point) == 3 for point in arm):
        record["z_table_mm"] = float(np.mean([point[2] for point in arm]))
    return record


def record_from_auto(previous, H, used_arm_mm, image_size, observation_height_m=LEGACY_JAW_HEIGHT_M):
    """Die automatische Backenmessung liefert eine Abbildung in der Höhe der Messfahrt."""
    size = _size(image_size)
    if len(used_arm_mm) < 4:
        raise ValueError("Zu wenige Punkte für die automatische Einmessung.")
    fitted = np.asarray(H, dtype=float)
    if fitted.shape != (3, 3) or not np.isfinite(fitted).all() or np.linalg.matrix_rank(fitted) < 3:
        raise ValueError("Ungültige automatische Tischabbildung.")
    profile = dict(previous.get("table_camera", {}))
    profile["image_size"] = list(size)
    source = {"H": fitted.tolist(), "height_m": _number(observation_height_m, "Messhöhe"),
              "image_size": list(size), "curvature": profile.get("curvature", 0.0)}
    return _auto_record(previous, profile, source, used_arm_mm)


def _auto_record(previous, profile, source, used_arm_mm):
    profile = dict(profile, auto_fit=source, reference_source="auto")
    for key in ("raw_pixels", "arm_mm"):
        profile.pop(key, None)
    previous_model = TableCalibration.from_record(previous)
    if previous_model.H is not None:
        profile["table_center_m"] = previous_model.table_center_m.tolist()
    arm = np.asarray(used_arm_mm, dtype=float)
    fitted = np.asarray(source["H"], dtype=float)
    size = profile["image_size"]
    k = profile.get("curvature", 0.0)
    if source["image_size"] != size or source["curvature"] != k:
        # Bei jeder Änderung der Linse vom ursprünglichen Backenmodell ausgehen.
        # So pflanzen sich Rundungs- und Anpassungsfehler der Vorschau nicht fort.
        xy = arm[:, :2] / 1000
        source_lens = RadialLens(source["image_size"], source["curvature"])
        raw = source_lens.raw(_project(np.linalg.inv(fitted), xy))
        raw = (raw + 0.5) * (np.asarray(size) / source["image_size"]) - 0.5
        corrected = RadialLens(size, k).corrected(raw)
        fitted, _ = cv2.findHomography(corrected, xy)
        if fitted is None:
            raise ValueError("Automatische Messpunkte ergeben keine eindeutige Tischabbildung.")
    record = dict(previous, arm_mm=arm.tolist(),
                  pixels=None, auto=True, H=fitted.tolist(), table_camera=profile)
    model = TableCalibration.from_record(record)
    if model.camera_height is not None and model.table_height is not None:
        inv_scale = 1 / model._height_scale(source["height_m"])
        shift = model.camera_xy_m * (1 - inv_scale)
        to_plane = np.array([[inv_scale, 0, shift[0]], [0, inv_scale, shift[1]], [0, 0, 1]])
        record["H"] = (to_plane @ fitted).tolist()
    return record
