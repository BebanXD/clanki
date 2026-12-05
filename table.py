"""Tischkamera: Werkzeuge per OpenCV vom hellen Tisch trennen, per DINOv2 wiedererkennen.

Ablauf: Hintergrund schätzen → alles deutlich Dunklere/Farbigere ist Werkzeug → Umriss je Werkzeug
→ Ausschnitt längs ausrichten → DINOv2-Merkmal → nächste angelernte Vorlage (Kosinus).
"""
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REFS = os.path.join(HERE, "models/tool-refs.npz")

# Kalibrierknöpfe
BG_MEDIAN = 21      # Median-Fenster auf 1/4-Bild (~84 px im Original), größer als das breiteste Werkzeug
DARK_DIFF = 40      # so viel dunkler als der Tisch zählt als Werkzeug
SAT_MIN = 90        # so farbig zählt als Werkzeug (rote Griffe)
MIN_AREA = 0.002    # Anteil der Bildfläche
MAX_AREA = 0.15     # größer = Arm, Ärmel, Tischkante → ignorieren
MIN_SIM = 0.45      # darunter: "unknown"
ZONE_MIN = 0.2      # helle Ablagefläche muss mindestens so viel vom Bild ausmachen, sonst ganzes Bild
ZONE_MAX_SAT = 45   # Ablagefläche ist farblos (weiß/grau); Holz, Teppich usw. sind gesättigter
ZONE_INSET = 15     # px; so weit wird ihr Rand eingezogen (Kante und Schatten zählen nicht als Werkzeug)


def find_zone(frame):
    """Helle Ablagefläche selbst finden: größte helle UND farblose Fläche (heller Holzboden ist hell, aber
    orange), Löcher der Werkzeuge per konvexer Hülle geschlossen, Rand etwas eingezogen.
    -> Maske, oder None, wenn keine klare Fläche da ist."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, bright = cv2.threshold(cv2.GaussianBlur(gray, (9, 9), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright &= ((cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[..., 1] < ZONE_MAX_SAT) * 255).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))  # Brücken über Holzmaserung kappen
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    if n < 2:
        return None
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[biggest, cv2.CC_STAT_AREA] < ZONE_MIN * gray.size:
        return None
    pts = cv2.findNonZero((labels == biggest).astype(np.uint8))
    zone = np.zeros_like(gray)
    cv2.fillPoly(zone, [cv2.convexHull(pts)], 255)
    return cv2.erode(zone, np.ones((ZONE_INSET, ZONE_INSET), np.uint8))


def segment(frame, roi=None, border=False):
    """-> Liste von Konturen (je Werkzeug eine). roi = Polygon in Pixeln (Tischzone); ohne roi wird die helle
    Ablagefläche selbst gesucht, damit Boden und Umgebung neben der Fläche nicht als Werkzeug zählen."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Tisch-Helligkeit je Stelle: Median über eine Umgebung größer als ein Werkzeug (auf 1/4 Größe, schnell).
    # Median statt Maximum: Glanzlichter und Helligkeitsverläufe auf matten Platten stören sonst.
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    bg = cv2.resize(cv2.medianBlur(small, BG_MEDIAN), (gray.shape[1], gray.shape[0]))
    dark = cv2.subtract(bg, gray) > DARK_DIFF
    sat = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[..., 1] > SAT_MIN
    mask = ((dark | sat) * 255).astype(np.uint8)
    if roi is not None:
        zone = np.zeros_like(mask)
        cv2.fillPoly(zone, [np.int32(roi)], 255)
        mask &= zone
    elif (zone := find_zone(frame)) is not None:
        mask &= zone
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = mask.shape
    area = H * W

    def inside(c):  # am Bildrand = Ärmel, Tischkante, Halbes -> kein greifbares Werkzeug
        x, y, w, h = cv2.boundingRect(c)
        return x > 2 and y > 2 and x + w < W - 2 and y + h < H - 2

    return [c for c in contours if MIN_AREA * area < cv2.contourArea(c) < MAX_AREA * area and (border or inside(c))]


def crop(frame, contour, size=224):
    """Werkzeug ausschneiden, Längsachse waagerecht drehen, Rest weiß, quadratisch auf size."""
    (cx, cy), (w, h), a = cv2.minAreaRect(contour)
    if w < h:
        w, h, a = h, w, a + 90
    mask = np.zeros(frame.shape[:2], np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    only = frame.copy()
    only[mask == 0] = 255
    M = cv2.getRotationMatrix2D((cx, cy), a, 1.0)
    rot = cv2.warpAffine(only, M, (frame.shape[1], frame.shape[0]), borderValue=(255, 255, 255))
    side = int(max(w, h) * 1.1) + 2
    x0, y0 = int(cx - side / 2), int(cy - side / 2)
    pad = cv2.copyMakeBorder(rot, side, side, side, side, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    out = pad[y0 + side:y0 + 2 * side, x0 + side:x0 + 2 * side]
    return cv2.resize(out, (size, size))


class Embedder:
    def __init__(self):
        import torch
        os.environ.setdefault("TORCH_HOME", os.path.join(HERE, "models/torch"))
        self.torch = torch
        self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def __call__(self, crops):
        """BGR-Ausschnitte -> normierte Merkmale (N, 384)."""
        if not crops:
            return np.zeros((0, 384), np.float32)
        x = self.torch.from_numpy(np.stack([c[..., ::-1] for c in crops]).copy()).permute(0, 3, 1, 2).float() / 255
        with self.torch.no_grad():
            f = self.model((x - self.mean) / self.std)
        return self.torch.nn.functional.normalize(f, dim=-1).numpy()


class ToolFinder:
    def __init__(self):
        self.embed = Embedder()
        self.refs = np.load(REFS) if os.path.exists(REFS) else None

    def detect(self, frame, roi=None):
        """-> [{name, conf, box, center, angle, poly}] wie vision.Vision.detect."""
        from vision import grasp
        contours = segment(frame, roi)
        crops = [crop(frame, c) for c in contours]
        # Drehung um 180° ist nach dem Ausrichten noch offen: beide Lagen vergleichen, bessere zählt
        feats = self.embed(crops + [cv2.rotate(c, cv2.ROTATE_180) for c in crops])
        out = []
        for i, c in enumerate(contours):
            name, sim = "unknown", 0.0
            if self.refs is not None:
                sims = np.maximum(feats[i] @ self.refs["feats"].T, feats[i + len(crops)] @ self.refs["feats"].T)
                j = int(sims.argmax())
                if sims[j] >= MIN_SIM:
                    name, sim = str(self.refs["names"][j]), float(sims[j])
            poly = c[:, 0, :].astype(np.float32)
            x, y, w, h = cv2.boundingRect(c)
            center, angle = grasp(poly)
            out.append({"name": name, "conf": sim, "box": [x, y, x + w, y + h],
                        "center": center, "angle": angle, "poly": poly})
        return out


def teach(images, names):
    """Je Bild und Werkzeug ins Werkzeug klicken (c = fehlt). Speichert die Vorlagen nach REFS."""
    items = []
    for path in images:
        frame = cv2.imread(path)
        contours = segment(frame)
        for n in names:
            click = []
            win = f"Klick auf '{n}'  (c = nicht im Bild)"
            cv2.namedWindow(win)
            cv2.setMouseCallback(win, lambda e, x, y, *_: e == cv2.EVENT_LBUTTONDOWN and click.append((x, y)))
            hit = None
            while hit is None:
                img = frame.copy()
                cv2.drawContours(img, contours, -1, (0, 200, 0), 2)
                cv2.imshow(win, img)
                if cv2.waitKey(30) & 0xFF == ord("c"):
                    break
                while click:
                    p = click.pop()
                    inside = [c for c in contours if cv2.pointPolygonTest(c, (float(p[0]), float(p[1])), False) >= 0]
                    hit = inside[0] if inside else None
            cv2.destroyWindow(win)
            if hit is not None:
                items.append((frame, hit, n))
    save_refs(items)


def ref_feats(items, embed):
    """[(frame, kontur, name)] -> (merkmale, namen); jede Vorlage auch um 180° gedreht."""
    crops = [crop(f, c) for f, c, _ in items]
    feats = embed(crops + [cv2.rotate(c, cv2.ROTATE_180) for c in crops])
    names = [n for _, _, n in items] * 2
    return feats, np.array(names)


def save_refs(items, keep=True, embed=None):
    """Vorlagen speichern (und an bestehende anhängen). -> Anzahl Vorlagen je Name."""
    feats, names = ref_feats(items, embed or Embedder())
    if keep and os.path.exists(REFS):  # bestehende Vorlagen behalten, neue dazu
        old = np.load(REFS)
        feats, names = np.concatenate([old["feats"], feats]), np.concatenate([old["names"], names])
    np.savez(REFS, feats=feats, names=names)
    counts = {str(n): int((names == n).sum()) // 2 for n in dict.fromkeys(names)}
    print("Vorlagen:", counts, "->", REFS)
    return counts
