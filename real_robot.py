"""Der echte Roboter hinter dem Robot-Vertrag (robot.py).

Echt: LiDAR (lidar.py), Person = Richtung aus der Vorderkamera + Abstand aus dem LiDAR,
Werkzeuge aus der Tischkamera. Platzhalter bis die Hardware da ist: Fahrbasis, Tisch, Arm
(protokollieren nur und tun so, als bräuchten sie Zeit, damit die Ablaufsteuerung normal läuft).
"""
import math
import os
import sys
import threading
import time

from robot import TABLE_LEVELS, TOOLS

# Kalibrierknopf: welche Kamera wo steckt; pi0/pi1 = Flachbandkabel, 0/1/… = USB (/dev/videoN)
FRONT_CAM = os.environ.get("CLANKI_FRONT_CAM", "pi0")
TABLE_CAM = os.environ.get("CLANKI_TABLE_CAM", "pi1")
PERSON_STALE = 0.5   # s; ältere Personenerkennung zählt nicht
FUSE_WIDTH = math.radians(10)  # Kalibrierknopf: LiDAR-Sektor um die Kamera-Richtung, aus dem der Abstand kommt


def fuse(bearing, cam_dist, scan, width=FUSE_WIDTH):
    """Abstand zur Person: LiDAR in Kamera-Richtung (genau), sonst die grobe Kameraschätzung."""
    near = [d for a, d in scan if abs(math.remainder(a - bearing, 2 * math.pi)) <= width / 2 and 0 < d < 8.0]
    return min(near) if near else cam_dist


def log(text):
    print(f"[robot] {text}", file=sys.stderr, flush=True)


class RealRobot:
    def __init__(self, lidar=None):
        from lidar import Lidar
        self.lidar = lidar or Lidar()
        self.level, self.arm, self.holding = "low", "home", None
        self.v = self.w = 0.0
        self._busy_until = 0.0
        self._person, self._person_stamp = None, 0.0
        self._front = self._table = None
        threading.Thread(target=self._watch_front, daemon=True).start()

    # --- Wahrnehmung (echt) ---
    def scan(self):
        return self.lidar.scan()

    def person(self):
        if self._person is None or time.monotonic() - self._person_stamp > PERSON_STALE:
            return None
        bearing, cam_dist = self._person
        return bearing, fuse(bearing, cam_dist, self.scan())

    def tools(self):
        """Tischkamera auf Anfrage (~1–2 s auf dem Pi): name -> (x, y) in Arm-Koordinaten."""
        try:
            if self._table is None:
                import vision
                self._table = (vision.Vision(("table",)), vision.open_source(["--cam", TABLE_CAM]))
            v, grab = self._table
            frame = grab()
            dets = [d for d in v.detect(frame) if d["name"] in TOOLS]
        except Exception as e:  # keine Kamera, kein Problem: dann liegt eben nichts auf dem Tisch
            log(f"Tischkamera: {e}")
            return {}
        if v.H is not None:
            return v.tools(dets)
        # ponytail: Platzhalter-Abbildung ohne calib.json, bis die Tischmarken eingemessen sind
        h, w = frame.shape[:2]
        return {d["name"]: (0.12 + 0.23 * (1 - d["center"][1] / h), 0.15 - 0.3 * d["center"][0] / w) for d in dets}

    def _watch_front(self):
        try:
            import vision
            v, grab = vision.Vision(("front",)), vision.open_source(["--cam", FRONT_CAM])
        except Exception as e:
            log(f"Vorderkamera nicht verfügbar, sehe keine Personen: {e}")
            return
        while True:
            frame = grab()
            p = v.person(v.detect(frame), frame.shape)
            if p:
                self._person, self._person_stamp = p, time.monotonic()

    # --- Aktoren (Platzhalter) ---
    # ponytail: Fahrbasis, Tisch und RoArm-M2 fehlen noch; hier deren Ansteuerung einsetzen
    def drive(self, v, w):
        if (round(v, 2), round(w, 2)) != (round(self.v, 2), round(self.w, 2)):
            log(f"fahren v={v:.2f} m/s w={w:.2f} rad/s")
        self.v, self.w = v, w

    def table(self, level):
        assert level in TABLE_LEVELS, level
        log(f"Tisch -> {level}")
        self.level = level
        self._hold(2.0)

    def arm_pick(self, name, x, y):
        log(f"Arm greift {name} bei ({x:.2f}, {y:.2f}) m")
        self.holding, self.arm = name, "holding"
        self._hold(2.5)

    def arm_handover(self):
        log("Arm reicht rüber")
        self.arm = "handover"
        self._hold(1.5)

    def arm_release(self):
        log("Greifer auf, Arm in Ruhepose")
        self.holding, self.arm = None, "home"
        self._hold(1.5)

    def busy(self):
        return time.monotonic() < self._busy_until

    def _hold(self, s):
        self._busy_until = time.monotonic() + s

    def stop(self):
        self.drive(0, 0)
        self.lidar.close()


if __name__ == "__main__" and sys.argv[1:] == ["live"]:
    # Live: Person (Kamera + LiDAR-Abstand) und Freiraum vorn, jede halbe Sekunde
    from lidar import sector
    robot = RealRobot()
    while True:
        time.sleep(0.5)
        p = robot.person()
        who = f"Person {math.degrees(p[0]):+4.0f}° in {p[1]:.2f} m" if p else "keine Person"
        print(f"{who:28s}  frei vorn {sector(robot.scan(), 0):.2f} m", flush=True)
elif __name__ == "__main__":
    # Selbsttest der Abstands-Fusion (ohne Hardware)
    from lidar import to_bins
    scan = to_bins([(15, 358.0, 1200), (15, 2.0, 1250), (15, 90.0, 400)])  # Person ~vorn in 1,2 m, Wand rechts
    assert abs(fuse(0.0, 3.0, scan) - 1.2) < 1e-9          # LiDAR schlägt die grobe Kameraschätzung
    assert fuse(math.radians(45), 3.0, scan) == 3.0        # dort kein Echo -> Kameraschätzung
    assert abs(fuse(math.radians(-90), 3.0, scan) - 0.4) < 1e-9
    print("ok")
