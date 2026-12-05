"""Selbstortung nur mit dem LiDAR: Rasterkarte aufbauen und die eigene Position darin schätzen.

Jeder neue Scan wird so verschoben/gedreht, dass seine Punkte am besten auf die bisherigen Wände
der Karte fallen (Suche erst grob, dann fein). Ohne Radsensoren: Startwert ist die letzte Position,
daher darf sich der Roboter zwischen zwei Scans nur begrenzt bewegen (SEARCH_* unten).

Koordinaten: Welt in m, Start = (0, 0), Blick entlang +x; Winkel gegen den Uhrzeigersinn.

  uv run slam.py test     Selbsttest im simulierten Raum
"""
import heapq
import math

import cv2
import numpy as np

RES = 0.05            # m je Kachel
SIZE = 30.0           # m Kantenlänge der Karte (Start in der Mitte)
L_OCC, L_FREE, L_MAX = 0.85, -0.4, 4.0   # Log-Odds: Treffer, freier Strahl, Begrenzung
MAX_RANGE = 8.0       # m; weiter weg ist der C1 zu ungenau für die Karte
# Kalibrierknöpfe der Suche: so viel darf sich der Roboter zwischen zwei Scans höchstens bewegen
SEARCH_XY = 0.35      # m
SEARCH_TH = math.radians(15)
MIN_POINTS = 60       # weniger Punkte (z. B. abgedeckt) -> Position nicht schätzen
PERSON_R = 0.4        # m: LiDAR-Punkte so nah an der erkannten Person kommen nicht in die Karte
# Wegplanung
PLAN_RES = 0.10       # m je Kachel (gröber als die Karte, sonst ist A* in Python zu langsam)
ROBOT_R = 0.35        # m: so weit hält der geplante Weg Wände auf Abstand (halbe Roboterbreite + Luft)
LOOKAHEAD = 0.7       # m: Richtung = Wegpunkt so weit voraus


class Slam:
    def __init__(self):
        n = int(SIZE / RES)
        self.logodds = np.zeros((n, n), np.float32)
        self.field = np.zeros((n, n), np.float32)  # weichgezeichnete Wände: Gütemaß für die Suche
        self.pose = (0.0, 0.0, 0.0)
        self.path = [self.pose]
        self.scans = 0
        self.route = []  # zuletzt geplanter Weg [(x, y)] in m

    # --- Umrechnung ---
    def cells(self, xy):
        return np.floor(xy / RES + self.logodds.shape[0] / 2).astype(np.int32)

    def world(self, points, pose):
        """[(winkel, distanz)] im Roboter -> Nx2 Weltkoordinaten."""
        a = np.array([p[0] for p in points], np.float32) + pose[2]
        d = np.array([p[1] for p in points], np.float32)
        return np.stack([pose[0] + d * np.cos(a), pose[1] + d * np.sin(a)], 1)

    # --- Kern ---
    def update(self, points, person=None):
        """Neuen Scan einordnen (Position schätzen) und in die Karte eintragen. -> Pose (x, y, theta).
        person = (winkel, distanz) im Roboter: Punkte dort sind keine Wand und bleiben draußen."""
        pts = [(a, d) for a, d in points if d < MAX_RANGE]
        if person:
            px, py = person[1] * math.cos(person[0]), person[1] * math.sin(person[0])
            pts = [(a, d) for a, d in pts if math.hypot(d * math.cos(a) - px, d * math.sin(a) - py) > PERSON_R]
        if len(pts) < MIN_POINTS:
            return self.pose
        if self.scans:
            self.pose = self.match(pts, self.pose)
        self.insert(pts, self.pose)
        self.scans += 1
        if math.dist(self.path[-1][:2], self.pose[:2]) > 0.05:
            self.path.append(self.pose)
        return self.pose

    def score(self, pts, pose, offsets):
        """Güte je Verschiebung (in Kacheln) für eine Drehung: Summe des Wandfelds unter den Punkten."""
        c = self.cells(self.world(pts, pose))
        n = self.field.shape[0]
        ix = np.clip(c[:, 0][None, :] + offsets[:, 0][:, None], 0, n - 1)
        iy = np.clip(c[:, 1][None, :] + offsets[:, 1][:, None], 0, n - 1)
        return self.field[iy, ix].sum(1)

    def match(self, pts, start):
        # Ausgangspunkt: keine Bewegung. Nur ein wirklich besser passender Kandidat ersetzt ihn,
        # sonst wanderte die Pose bei Gleichstand (z. B. leere Karte) zum ersten Suchkandidaten.
        best = (float(self.score(pts, start, np.zeros((1, 2), np.int32))[0]), start)
        # grob: ganze Kacheln, 1,5°-Schritte; dann fein um das Beste herum
        for th_win, th_step, xy_win in ((SEARCH_TH, math.radians(1.5), SEARCH_XY),
                                        (math.radians(1.5), math.radians(0.25), 2 * RES)):
            r = int(round(xy_win / RES))
            g = np.arange(-r, r + 1)
            offsets = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
            x0, y0, t0 = best[1]
            for dth in np.arange(-th_win, th_win + 1e-9, th_step):
                pose = (x0, y0, t0 + dth)
                sc = self.score(pts, pose, offsets)
                i = int(np.argmax(sc))
                if sc[i] > best[0]:
                    best = (float(sc[i]), (x0 + offsets[i, 0] * RES, y0 + offsets[i, 1] * RES, t0 + dth))
        x, y, th = best[1]
        return x, y, math.remainder(th, 2 * math.pi)

    def insert(self, pts, pose):
        n = self.logodds.shape[0]
        ends = self.cells(self.world(pts, pose))
        origin = tuple(int(v) for v in self.cells(np.array([[pose[0], pose[1]]], np.float32))[0])
        free = np.zeros((n, n), np.uint8)
        for x, y in ends:
            cv2.line(free, origin, (int(x), int(y)), 1)
        occ = np.zeros((n, n), np.uint8)
        ok = (ends[:, 0] >= 0) & (ends[:, 0] < n) & (ends[:, 1] >= 0) & (ends[:, 1] < n)
        occ[ends[ok, 1], ends[ok, 0]] = 1
        self.logodds += L_FREE * (free & (1 - occ)) + L_OCC * occ
        np.clip(self.logodds, -L_MAX, L_MAX, out=self.logodds)
        wall = (self.logodds > 0.5).astype(np.float32)  # ein Treffer (L_OCC) zählt schon als Wand
        self.field = cv2.GaussianBlur(wall, (0, 0), 1.5)

    # --- Wegplanung ---
    def plan(self, goal, start=None):
        """A* auf der Karte von start (Standard: eigene Pose) zu goal (x, y in m) -> [(x, y)] oder [].
        Wände werden um ROBOT_R aufgedickt; Unbekanntes gilt als frei (sonst plant er nie ins Neue)."""
        start = start or self.pose[:2]
        k = int(round(PLAN_RES / RES))
        n = self.logodds.shape[0] // k
        wall = (self.logodds[:n * k, :n * k] > 0.5).reshape(n, k, n, k).any(axis=(1, 3)).astype(np.uint8)
        r = int(math.ceil(ROBOT_R / PLAN_RES))
        blocked = cv2.dilate(wall, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))

        def cell(p):
            return tuple(int(np.clip(math.floor(v / PLAN_RES + n / 2), 0, n - 1)) for v in p)
        s, g = cell(start), cell(goal)
        # Start und Ziel selbst freiräumen: der Roboter steht oft näher als ROBOT_R an etwas, die Person auch
        for c in (s, g):
            cv2.circle(blocked, c, r, 0, -1)
            blocked[c[1], c[0]] = 0
        # ponytail: einfaches A* in Python, ~0,1 s auf dem Pi für einen Raum; bei großen Hallen Suchgebiet begrenzen
        steps = [(dx, dy, math.hypot(dx, dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
        cost, came, todo = {s: 0.0}, {s: None}, [(0.0, s)]
        while todo:
            _, c = heapq.heappop(todo)
            if c == g:
                break
            for dx, dy, d in steps:
                nb = (c[0] + dx, c[1] + dy)
                if not (0 <= nb[0] < n and 0 <= nb[1] < n) or blocked[nb[1], nb[0]]:
                    continue
                new = cost[c] + d
                if new < cost.get(nb, 1e9):
                    cost[nb], came[nb] = new, c
                    heapq.heappush(todo, (new + math.dist(nb, g), nb))
        if g not in came:
            self.route = []
            return []
        path, c = [], g
        while c:
            path.append(((c[0] + 0.5 - n / 2) * PLAN_RES, (c[1] + 0.5 - n / 2) * PLAN_RES))
            c = came[c]
        self.route = path[::-1]
        return self.route

    def heading(self, route=None):
        """Winkel im Roboter (links +) zum Wegpunkt LOOKAHEAD voraus, oder None ohne Weg."""
        route = self.route if route is None else route
        if not route:
            return None
        x, y, th = self.pose
        p = next((q for q in route if math.dist(q, (x, y)) >= LOOKAHEAD), route[-1])
        return math.remainder(math.atan2(p[1] - y, p[0] - x) - th, 2 * math.pi)

    # --- Anzeige ---
    def image(self, person=None, size=480):
        """Karte als Bild: Wände dunkel, frei hell, unbekannt grau, Weg blau, Roboter rot, Person gelb."""
        prob = 1 / (1 + np.exp(-self.logodds))
        img = cv2.cvtColor((255 * (1 - prob)).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        known = np.argwhere(np.abs(self.logodds) > 0.3)
        y0, x0 = (known.min(0) - 20) if len(known) else (0, 0)
        y1, x1 = (known.max(0) + 20) if len(known) else img.shape[:2]
        for a, b in zip(self.path, self.path[1:]):
            cv2.line(img, tuple(int(v) for v in self.cells(np.float32([a[:2]]))[0]),
                     tuple(int(v) for v in self.cells(np.float32([b[:2]]))[0]), (255, 120, 0), 1)
        if len(self.route) > 1:
            cv2.polylines(img, [self.cells(np.float32(self.route)).reshape(-1, 1, 2)], False, (0, 170, 0), 1)
        x, y, th = self.pose
        c = tuple(int(v) for v in self.cells(np.float32([[x, y]]))[0])
        tip = tuple(int(v) for v in self.cells(np.float32([[x + 0.4 * math.cos(th), y + 0.4 * math.sin(th)]]))[0])
        cv2.arrowedLine(img, c, tip, (0, 0, 255), 2, tipLength=0.4)
        if person:
            p = self.cells(np.float32([[x + person[1] * math.cos(th + person[0]),
                                        y + person[1] * math.sin(th + person[0])]]))[0]
            cv2.circle(img, (int(p[0]), int(p[1])), 4, (0, 220, 255), -1)
        crop = np.flipud(img[max(y0, 0):y1, max(x0, 0):x1])  # Bildzeilen nach unten, Welt-y nach oben
        h, w = crop.shape[:2]
        k = size / max(h, w)
        return cv2.resize(np.ascontiguousarray(crop), (max(1, int(w * k)), max(1, int(h * k))),
                          interpolation=cv2.INTER_NEAREST)


# --- Selbsttest: simulierter Raum ---
def raycast(walls, pose, n=400, noise=0.01, rng=None):
    """LiDAR-Scan im Raum aus Wandstrecken [(x1,y1,x2,y2)]: [(winkel, distanz)] wie lidar.to_points."""
    rng = rng or np.random.default_rng(0)
    x, y, th = pose
    out = []
    for a in np.linspace(-math.pi, math.pi, n, endpoint=False):
        dx, dy = math.cos(th + a), math.sin(th + a)
        best = None
        for x1, y1, x2, y2 in walls:
            ex, ey = x2 - x1, y2 - y1
            den = dx * ey - dy * ex
            if abs(den) < 1e-9:
                continue
            t = ((x1 - x) * ey - (y1 - y) * ex) / den   # Abstand entlang des Strahls
            u = ((x1 - x) * dy - (y1 - y) * dx) / den   # Lage auf der Wand
            if t > 0 and 0 <= u <= 1 and (best is None or t < best):
                best = t
        if best and best < MAX_RANGE:
            out.append((float(a), best + rng.normal(0, noise)))
    return out


def selftest():
    # Raum 7 x 5 m (Start bei 1,5|1,5), mit Tisch und Schrank, damit nicht alles symmetrisch ist
    ox, oy = -1.5, -1.5
    walls = [(ox, oy, ox + 7, oy), (ox + 7, oy, ox + 7, oy + 5), (ox + 7, oy + 5, ox, oy + 5), (ox, oy + 5, ox, oy),
             (1.0, 1.0, 2.0, 1.0), (2.0, 1.0, 2.0, 1.6), (2.0, 1.6, 1.0, 1.6), (1.0, 1.6, 1.0, 1.0),
             (4.5, -1.5, 4.5, -0.7), (4.5, -0.7, 5.5, -0.7)]
    slam, rng = Slam(), np.random.default_rng(1)
    truth = (0.0, 0.0, 0.0)
    # Fahrt: geradeaus, Kurve links, Stück zurück; je Scan bis 6 cm und 3°
    steps = [(0.06, 0.0)] * 40 + [(0.04, math.radians(3))] * 30 + [(0.05, 0.0)] * 25
    for v, w in steps:
        th = truth[2] + w
        truth = (truth[0] + v * math.cos(th), truth[1] + v * math.sin(th), th)
        slam.update(raycast(walls, truth, rng=rng))
    ex = math.dist(slam.pose[:2], truth[:2])
    eth = abs(math.degrees(math.remainder(slam.pose[2] - truth[2], 2 * math.pi)))
    assert ex < 0.15 and eth < 3, (slam.pose, truth, ex, eth)

    # Person vor dem Roboter: ihre Punkte dürfen nicht als Wand in die Karte
    person_world = (slam.pose[0] + math.cos(slam.pose[2]), slam.pose[1] + math.sin(slam.pose[2]))
    legs = [(math.atan2(dy, 1.0), math.hypot(1.0, dy)) for dy in np.linspace(-0.12, 0.12, 15)]
    hidden = [(a, d) for a, d in raycast(walls, slam.pose, rng=rng) if abs(a) > 0.13]  # Beine verdecken die Wand
    for _ in range(20):  # Person steht 2 s da
        slam.update(hidden + legs, person=(0.0, 1.0))
    cx, cy = slam.cells(np.float32([person_world]))[0]
    walls_near = (slam.logodds[cy - 4:cy + 5, cx - 4:cx + 5] > 0.5).sum()
    assert walls_near == 0, f"Person als Wand eingetragen ({walls_near} Kacheln)"

    # Weg um den Tisch (1..2 | 1..1,6) herum: gerade Linie ginge mitten durch
    route = slam.plan((3.0, 1.3), start=(0.0, 1.3))
    assert route, "kein Weg gefunden"
    length = sum(math.dist(a, b) for a, b in zip(route, route[1:]))
    assert length > 3.3, length
    assert all(not (0.95 < x < 2.05 and 0.95 < y < 1.65) for x, y in route), "Weg durch den Tisch"
    img = slam.image(person=(0.0, 1.0))
    assert img.shape[0] > 50 and img.shape[1] > 50
    print(f"ok  ({len(steps)} Scans, Fehler am Ende {ex * 100:.1f} cm, {eth:.1f}°; Umweg um den Tisch {length:.1f} m)")
    return img


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["test"]:
        cv2.imwrite("/tmp/slam_test.png", selftest())
