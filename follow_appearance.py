"""Experimentelle Kopfmerkmale für die Vorderkamera (BGR, ohne zusätzliches Modell)."""
import cv2
import numpy as np


# Kalibrierknöpfe für den Weißabgleich der Vorderkamera. OpenCV-HSV: H 0..179, S/V 0..255.
WHITE_S_MAX, WHITE_V_MIN = 58, 158
RED_H_MAX, RED_H_MIN_WRAP = 17, 170  # Kupfer/Rot und Rot am anderen Ende des Farbkreises
RED_S_MIN, RED_V_MIN = 96, 42
MIN_COVERAGE, MIN_CONTRAST = 0.45, 0.18  # Anteil im Scheitel und Vorsprung vor dem Hintergrund
MIN_PATCH = 1 / 3  # Kalibrierknopf: zusammenhängender Anteil; Strähnen/Schatten dürfen ihn unterbrechen


def matches_appearance(frame, detection, appearance):
    """Liegt die gesuchte Farbe am Scheitel dieser Person? Erwartet das unbearbeitete Kamerabild."""
    if detection["name"] != "person" or appearance not in ("red_hair", "white_cap"):
        return False
    x1, y1, x2, y2 = detection["box"]
    width, height = x2 - x1, y2 - y1
    h, w = frame.shape[:2]
    if not np.isfinite(detection["box"]).all() or width < 12 or height < 20 or y1 < 1:
        return False

    # Ohne Pose: schmaler Ausschnitt am oberen Boxrand, auch bei sitzenden Personen.
    cx = (x1 + x2) / 2
    rise = min(0.22 * height, 0.42 * width)  # Abstand Boxoberkante -> Augenhöhe
    if detection.get("kpts") is not None:
        face = np.asarray(detection["kpts"])[:5]  # COCO: Nase, Augen, Ohren
        visible = face[(face[:, 2] >= 0.5) & (face[:, 0] >= x1) & (face[:, 0] <= x2)
                       & (face[:, 1] > y1) & (face[:, 1] < y2)]
        if len(visible):
            cx, face_y = visible[:, :2].mean(axis=0)
            # Bei erhobenen Armen liegt die Boxoberkante ggf. weit über dem Kopf.
            rise = min(face_y - y1, 0.32 * height, 0.5 * width)
            y1 = face_y - rise

    radius = 0.55 * rise
    top, bottom = round(y1 + 0.10 * rise), round(y1 + 0.65 * rise)
    if radius < 3 or bottom - top < 4 or bottom > h or cx - radius < 0 or cx + radius >= w:
        return False

    # Feste Zahl von Stichproben pro Person. Der mittlere Streifen liegt auf dem Kopf,
    # die äußeren Streifen daneben, damit z. B. eine weiße Wand allein nicht genügt.
    xs = np.linspace(cx - 2 * radius, cx + 2 * radius, 48).round().astype(int).clip(0, w - 1)
    ys = np.linspace(top, bottom - 1, 12).round().astype(int)
    hsv = cv2.cvtColor(frame[ys[:, None], xs], cv2.COLOR_BGR2HSV)
    hue, sat, value = cv2.split(hsv)
    if appearance == "white_cap":
        mask = (sat <= WHITE_S_MAX) & (value >= WHITE_V_MIN)
    else:
        mask = ((hue <= RED_H_MAX) | (hue >= RED_H_MIN_WRAP)) & (sat >= RED_S_MIN) & (value >= RED_V_MIN)
    # Lamellen/Reflexe hinter einem zur Seite geneigten Kopf sind oft viele getrennte Flecken.
    center = mask[:, 12:36].astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(center)
    patch = stats[1:, cv2.CC_STAT_AREA].max(initial=0) / center.size
    crown = center.mean()
    background = (mask[:, :8].mean() + mask[:, -8:].mean()) / 2
    return bool(patch >= MIN_PATCH and crown >= MIN_COVERAGE and crown - background >= MIN_CONTRAST)
