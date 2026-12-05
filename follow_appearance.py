"""Experimentelle Kopfmerkmale für die Vorderkamera (BGR, ohne zusätzliches Modell)."""
import math

import cv2
import numpy as np


# Kalibrierknöpfe für den Weißabgleich der Vorderkamera. OpenCV-HSV: H 0..179, S/V 0..255.
WHITE_S_MAX, WHITE_V_MIN = 80, 110
WHITE_RELATIVE_V = 0.72  # Mindesthelligkeit relativ zur hellsten Stelle im Kopfausschnitt
WHITE_SCENE_RATIO = 0.84  # eigenständiger Treffer: Helligkeit relativ zu hellen Stellen im ganzen Bild
WEAK_COVERAGE, WEAK_CONTRAST, WEAK_PATCH = 0.28, 0.12, 0.22  # nur zum Halten einer vorhandenen Spur
RED_H_MAX, RED_H_MIN_WRAP = 17, 170  # Kupfer/Rot und Rot am anderen Ende des Farbkreises
RED_S_MIN, RED_V_MIN = 96, 42
MIN_COVERAGE, MIN_CONTRAST = 0.45, 0.18  # Anteil im Scheitel und Vorsprung vor dem Hintergrund
MIN_PATCH = 1 / 3  # Kalibrierknopf: zusammenhängender Anteil; Strähnen/Schatten dürfen ihn unterbrechen


def _crown_bounds(frame, detection, *, clipped_pose=False):
    if detection["name"] != "person":
        return None
    x1, y1, x2, y2 = detection["box"]
    width, height = x2 - x1, y2 - y1
    h, w = frame.shape[:2]
    if not all(map(math.isfinite, detection["box"])) or width < 12 or height < 20:
        return None
    top_clipped = y1 < 1
    side_clipped = x1 <= 1 or x2 >= w - 1
    needs_face = clipped_pose and (top_clipped or side_clipped)
    if (top_clipped and not clipped_pose) or (needs_face and detection.get("kpts") is None):
        return None

    # Ohne Pose: schmaler Ausschnitt am oberen Boxrand, auch bei sitzenden Personen.
    cx = (x1 + x2) / 2
    rise = min(0.22 * height, 0.42 * width)  # Abstand Boxoberkante -> Augenhöhe
    if detection.get("kpts") is not None:
        face = np.asarray(detection["kpts"])[:5]  # COCO: Nase, Augen, Ohren
        # Nur fünf Punkte: die Indexliste vermeidet mehrere temporäre NumPy-Masken pro Person.
        upper_edge = max(0, y1)
        valid = [i for i, (x, y, confidence) in enumerate(face.tolist())
                 if confidence >= 0.5 and x1 <= x <= x2 and upper_edge < y < y2
                 and (not needs_face or (0 <= x < w and y < h))]
        # Bei abgeschnittener Box braucht es zwei Gesichtspunkte (davon Auge oder Nase).
        if needs_face and (len(valid) < 2 or valid[0] > 2):
            return None
        if valid:
            visible = face[valid]
            cx, face_y = visible[:, :2].mean(axis=0)
            # Bei erhobenen Armen liegt die Boxoberkante ggf. weit über dem Kopf.
            rise = min(face_y - y1, 0.32 * height, 0.5 * width)
            if top_clipped:
                # Der Scheitel kann knapp am Bildrand sein oder weit unter einer erhobenen Hand.
                # Sichtbare Gesichtsbreite begrenzt die Schätzung der Kopfhöhe.
                span = np.ptp(visible[:, 0])
                if face_y < max(8, 0.40 * span):
                    return None
                rise = min(rise, max(0.90 * span, 0.5 * rise), face_y)
            y1 = face_y - rise

    radius = 0.55 * rise
    top, bottom = round(y1 + 0.10 * rise), round(y1 + 0.65 * rise)
    # Bei einer am Seitenrand bestätigten Pose müssen mindestens drei Viertel des Scheitels sichtbar sein.
    margin = 0.5 * radius if clipped_pose and side_clipped else radius
    if radius < 3 or bottom - top < 4 or bottom > h or cx - margin < 0 or cx + margin >= w:
        return None
    return cx, radius, top, bottom


def white_cap_evidence(frame, detection):
    """0 = kein Hinweis, 1 = schwach (nur zum Halten einer Spur), 2 = eigenständiger Treffer."""
    bounds = _crown_bounds(frame, detection, clipped_pose=True)
    if bounds is None:
        return 0
    cx, radius, top, bottom = bounds
    # Vier zusätzliche Zeilen oberhalb des Scheitels zeigen z. B. eine durchgehende weiße Wand.
    dy = (bottom - top - 1) / 11
    mapping = np.array(((4 * radius / 47, 0, cx - 2 * radius), (0, dy, top - 6 * dy)))
    patch = cv2.warpAffine(frame, mapping, (48, 18), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_REPLICATE)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    peak = cv2.minMaxLoc(hsv[:, :, 2])[1]
    minimum = max(WHITE_V_MIN, round(WHITE_RELATIVE_V * peak))
    mask = cv2.inRange(hsv, (0, 0, minimum), (179, WHITE_S_MAX, 255))
    # Außerhalb des Bilds wiederholte Randpixel sind weder unabhängige Kopf- noch Hintergrundbelege.
    first, last = 0, 48
    if cx - 2 * radius < 0 or cx + 2 * radius >= frame.shape[1]:
        dx = mapping[0, 0]
        first = max(0, int(np.ceil((2 * radius - cx) / dx)))
        last = min(48, int(np.floor((frame.shape[1] - 1 - cx + 2 * radius) / dx)) + 1)
    head = slice(max(first, 12), min(last, 36))
    crown = mask[6:]
    center = crown[:, head]
    coverage = cv2.countNonZero(center) / center.size
    if coverage < WEAK_COVERAGE:
        return 0
    left, right = crown[:, first:8], crown[:, 40:last]
    if left.size == 0 and right.size == 0:
        return 0
    contrast = coverage - (cv2.countNonZero(left) + cv2.countNonZero(right)) / (left.size + right.size)
    if contrast < WEAK_CONTRAST:
        return 0
    if top >= 6 * dy:
        above = mask[:4, head]
        if cv2.countNonZero(above) / above.size >= coverage:
            return 0
    _, _, stats, _ = cv2.connectedComponentsWithStats(center)
    solid = stats[1:, cv2.CC_STAT_AREA].max(initial=0) / center.size
    if solid >= MIN_PATCH and coverage >= MIN_COVERAGE and contrast >= MIN_CONTRAST:
        # Ein grauer Fleck im Schatten kann lokal hell wirken. Für eine neue Spur mit
        # hellen Flächen der Szene vergleichen; 8. hellster Grünwert aus 240 Stichproben.
        scene = cv2.resize(frame, (20, 12), interpolation=cv2.INTER_NEAREST)[:, :, 1].ravel()
        reference = np.partition(scene, -8)[-8]
        if cv2.mean(hsv[6:, head, 2], mask=center)[0] >= WHITE_SCENE_RATIO * reference:
            return 2
    return int(solid >= WEAK_PATCH)


def matches_appearance(frame, detection, appearance):
    """Liegt die gesuchte Farbe am Scheitel dieser Person? Erwartet das unbearbeitete Kamerabild."""
    if appearance == "white_cap":
        return white_cap_evidence(frame, detection) == 2
    if appearance != "red_hair":
        return False
    bounds = _crown_bounds(frame, detection)
    if bounds is None:
        return False
    cx, radius, top, bottom = bounds

    # Feste Zahl von Stichproben pro Person. Der mittlere Streifen liegt auf dem Kopf,
    # die äußeren Streifen daneben, damit z. B. eine weiße Wand allein nicht genügt.
    xs = np.linspace(cx - 2 * radius, cx + 2 * radius, 48).round().astype(int).clip(0, frame.shape[1] - 1)
    ys = np.linspace(top, bottom - 1, 12).round().astype(int)
    hsv = cv2.cvtColor(frame[ys[:, None], xs], cv2.COLOR_BGR2HSV)
    low_red = cv2.inRange(hsv, (0, RED_S_MIN, RED_V_MIN), (RED_H_MAX, 255, 255))
    high_red = cv2.inRange(hsv, (RED_H_MIN_WRAP, RED_S_MIN, RED_V_MIN), (179, 255, 255))
    mask = cv2.bitwise_or(low_red, high_red)
    center = mask[:, 12:36]
    crown = cv2.countNonZero(center) / center.size
    if crown < MIN_COVERAGE:
        return False
    left, right = mask[:, :8], mask[:, -8:]
    background = (cv2.countNonZero(left) + cv2.countNonZero(right)) / (left.size + right.size)
    if crown - background < MIN_CONTRAST:
        return False
    # Lamellen/Reflexe hinter einem zur Seite geneigten Kopf sind oft viele getrennte Flecken.
    _, _, stats, _ = cv2.connectedComponentsWithStats(center)
    patch = stats[1:, cv2.CC_STAT_AREA].max(initial=0) / center.size
    return bool(patch >= MIN_PATCH)
