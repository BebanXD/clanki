"""Der echte Roboter hinter dem Robot-Vertrag (robot.py).

Echt: LiDAR (lidar.py), Person = Richtung aus der Vorderkamera + Abstand aus dem LiDAR,
Werkzeuge aus der Tischkamera. Platzhalter bis die Hardware da ist: Fahrbasis, Tisch, Arm
(protokollieren nur und tun so, als bräuchten sie Zeit, damit die Ablaufsteuerung normal läuft).
"""
import math
import os
import socket
import sys
import threading
import time

from robot import TABLE_LEVELS, TOOLS

# Kalibrierknopf: welche Kamera wo steckt; pi0/pi1 = Flachbandkabel, 0/1/… = USB (/dev/videoN)
FRONT_CAM = os.environ.get("CLANKI_FRONT_CAM", "pi0")
TABLE_CAM = os.environ.get("CLANKI_TABLE_CAM", "pi1")
# Kalibrierknopf: waagerechtes Sichtfeld der Vorderkamera in Grad; 120°-Weitwinkel (diagonal) ≈ 110° waagerecht
FRONT_HFOV = float(os.environ.get("CLANKI_FRONT_HFOV", 110 if FRONT_CAM.startswith("pi") else 70))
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
        self._table_lock = threading.Lock()
        self.table_watchers = 0  # offene /table-Streams; nur dann läuft die teure Erkennung für die Anzeige
        self.front_view = None
        self.table_dets = []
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
            v, grab = self.table_source()
            frame = grab()
            dets = [d for d in v.detect(frame) if d["name"] in TOOLS]
            self.table_dets = dets  # für die Live-Anzeige
        except Exception as e:  # keine Kamera, kein Problem: dann liegt eben nichts auf dem Tisch
            log(f"Tischkamera: {e}")
            return {}
        if v.H is not None:
            return v.tools(dets)
        # ponytail: Platzhalter-Abbildung ohne calib.json, bis die Tischmarken eingemessen sind
        h, w = frame.shape[:2]
        return {d["name"]: (0.12 + 0.23 * (1 - d["center"][1] / h), 0.15 - 0.3 * d["center"][0] / w) for d in dets}

    def table_source(self):
        """Tischkamera einmal öffnen (Lese-Thread hält das neueste Bild), dann gemeinsam nutzen."""
        with self._table_lock:  # Stream und Erkennung greifen gleichzeitig zu; nur einmal öffnen
            if self._table is None:
                import vision
                self._table = (vision.Vision(("table",)), vision.open_source(["--cam", TABLE_CAM]))
        return self._table

    def _watch_front(self):
        try:
            import vision
            vision.CAM_HFOV = math.radians(FRONT_HFOV)
            v, grab = vision.Vision(("front",)), vision.open_source(["--cam", FRONT_CAM])
        except Exception as e:
            log(f"Vorderkamera nicht verfügbar, sehe keine Personen: {e}")
            return
        while True:
            frame = grab()
            try:
                dets = v.detect(frame)
            except Exception as e:  # Hailo kann bei PCIe-Aussetzern hängen: neu verbinden statt still sterben
                log(f"Personenerkennung ausgefallen, verbinde neu: {e}")
                time.sleep(1)
                try:
                    v = vision.Vision(("front",))
                except Exception as e:
                    log(f"Neuverbindung gescheitert: {e}")
                continue
            self.front_view = (frame, dets, v)  # nur für die Live-Anzeige
            p = v.person(dets, frame.shape)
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


RADAR_RANGE = 6.0  # m; Radar-Ausschnitt in der Live-Ansicht (der C1 misst bis ~12 m)


def draw_radar(img, scan, person, size=220, rng=RADAR_RANGE):
    """LiDAR-Draufsicht unten rechts ins Bild: vorn = oben, links = links. Person als gelbe Linie."""
    import cv2
    h, w = img.shape[:2]
    cx, cy, r = w - size // 2 - 10, h - size // 2 - 10, size // 2
    cv2.circle(img, (cx, cy), r, (40, 40, 40), -1)
    to = lambda a, d: (int(cx - math.sin(a) * min(d, rng) / rng * r), int(cy - math.cos(a) * min(d, rng) / rng * r))
    for a, d in scan:
        cv2.line(img, (cx, cy), to(a, d), (60, 60, 200) if d < 1.0 else (70, 120, 70), 1)
    if person:
        cv2.line(img, (cx, cy), to(person[0], person[1]), (0, 220, 255), 3)
    cv2.circle(img, (cx, cy), 4, (255, 255, 255), -1)
    cv2.putText(img, f"{rng:.0f} m", (cx - r, cy - r + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)


def compose(robot):
    """Live-Bild: Vorderkamera mit Erkennung + Person/Abstand + LiDAR-Radar (schwarz, wenn keine Kamera)."""
    import cv2
    import numpy as np
    import vision
    p, scan = robot.person(), robot.scan()
    if robot.front_view:
        frame, dets, v = robot.front_view
        img = frame.copy()
        vision.draw(img, dets, v)
    else:
        img = np.zeros((480, 640, 3), np.uint8)
    who = f"Person {math.degrees(p[0]):+4.0f} Grad in {p[1]:.2f} m" if p else "keine Person"
    cv2.putText(img, who, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)
    draw_radar(img, scan, p)
    return img


TABLE_REFRESH = 3.0  # s; so oft läuft die (teure) Werkzeugerkennung für die Live-Anzeige


def compose_table(robot):
    """Live-Bild der Tischkamera mit den zuletzt erkannten Werkzeugen (Erkennung alle TABLE_REFRESH s)."""
    import cv2
    import numpy as np
    import vision
    try:
        v, grab = robot.table_source()
        img = grab().copy()
    except Exception as e:
        img = np.zeros((480, 640, 3), np.uint8)
        cv2.putText(img, f"Tischkamera: {e}"[:60], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        return img
    vision.draw(img, robot.table_dets, v)
    names = ", ".join(d["name"] for d in robot.table_dets) or "keine Werkzeuge"
    cv2.putText(img, names, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 220, 80), 2)
    return img


PAGE = b"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>Clanki</title><body style="margin:0;background:#111;color:#ddd;font-family:sans-serif">
<div style="display:flex;flex-wrap:wrap;gap:8px;padding:8px">
<figure style="margin:0;flex:1 1 480px"><figcaption>Vorn</figcaption><img src="/front" style="width:100%"></figure>
<figure style="margin:0;flex:1 1 480px"><figcaption>Tisch</figcaption><img src="/table" style="width:100%"></figure>
</div>"""


def serve(robot, port):
    """MJPEG-Stream von compose() unter http://<pi>:port/ (im Browser öffnen)."""
    import cv2
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Stream(BaseHTTPRequestHandler):
        def do_GET(self):
            view = {"/front": compose, "/table": compose_table}.get(self.path)
            if view is None:  # Übersichtsseite mit beiden Bildern
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(PAGE)
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            robot.table_watchers += view is compose_table
            try:
                while True:
                    jpg = cv2.imencode(".jpg", view(robot), [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg)
                                     + jpg + b"\r\n")
                    time.sleep(0.1)  # ~10 Bilder/s reichen und schonen WLAN und CPU
            except (BrokenPipeError, ConnectionResetError):
                pass  # Browser zu
            finally:
                robot.table_watchers -= view is compose_table

        def log_message(self, *args):
            pass

    class DualStack(ThreadingHTTPServer):
        address_family = socket.AF_INET6  # "::" nimmt unter Linux IPv6 und IPv4; NetBird-Namen lösen auch auf IPv6 auf

    threading.Thread(target=DualStack(("::", port), Stream).serve_forever, daemon=True).start()

    def refresh_tools():
        while True:
            if robot.table_watchers > 0:
                robot.tools()
            time.sleep(TABLE_REFRESH)
    threading.Thread(target=refresh_tools, daemon=True).start()
    log(f"Stream: http://<pi>:{port}/")


def live(args):
    """Konsole: Person + Freiraum vorn. --show/--full: Fenster am Pi, --http [PORT]: Stream fürs Netz."""
    from lidar import sector
    robot = RealRobot()
    if "--http" in args:
        i = args.index("--http")
        serve(robot, int(args[i + 1]) if i + 1 < len(args) and args[i + 1].isdigit() else 8080)
    show = "--show" in args or "--full" in args
    if show:
        import cv2
        cv2.namedWindow("Clanki", cv2.WINDOW_NORMAL)
        if "--full" in args:
            cv2.setWindowProperty("Clanki", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    last = 0.0
    while True:
        if time.monotonic() - last > 0.5:
            p = robot.person()
            who = f"Person {math.degrees(p[0]):+4.0f} Grad in {p[1]:.2f} m" if p else "keine Person"
            print(f"{who:30s}  frei vorn {sector(robot.scan(), 0):.2f} m", flush=True)
            last = time.monotonic()
        if not show:
            time.sleep(0.1)
            continue
        cv2.imshow("Clanki", compose(robot))
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break
    robot.stop()


def nearest_bearing(scan, lo=0.8, hi=3.0, max_angle=math.radians(70)):
    """Winkel des nächsten Objekts vorn im Abstandsfenster (beim Messen: die Person, Umgebung frei halten)."""
    hits = [(d, a) for a, d in scan if lo <= d <= hi and abs(a) <= max_angle]
    return min(hits)[1] if hits else None


def fit_hfov(samples):
    """[(x im Bild -1..1, LiDAR-Winkel)] -> waagerechtes Sichtfeld in Grad (Median über Punkte abseits der Mitte)."""
    ratios = sorted(2 * math.degrees(a) / x for x, a in samples if abs(x) > 0.25 and a * x > 0)
    return ratios[len(ratios) // 2] if ratios else None


def measure_fov(seconds=20):
    """Person läuft in 1,5–2 m quer vor dem Roboter; Kamera-Bildposition gegen LiDAR-Winkel -> Sichtfeld."""
    robot, samples, end = RealRobot(), [], time.monotonic() + seconds
    print(f"{seconds} s: in 1,5–2 m Abstand langsam von ganz links nach ganz rechts gehen, sonst niemand davor.", flush=True)
    while time.monotonic() < end:
        time.sleep(0.15)
        view, a = robot.front_view, nearest_bearing(robot.scan())
        if not view or a is None:
            continue
        frame, dets, _ = view
        people = [d for d in dets if d["name"] == "person"]
        if len(people) == 1:  # bei mehreren Personen ist die Zuordnung zum LiDAR unsicher
            w = frame.shape[1]
            x = -(people[0]["center"][0] - w / 2) / (w / 2)  # links positiv, wie der LiDAR
            samples.append((x, a))
            print(f"  Bild {x:+.2f}  LiDAR {math.degrees(a):+5.1f}°", flush=True)
    hfov = fit_hfov(samples)
    print(f"Sichtfeld waagerecht: {hfov:.0f}° (aus {len(samples)} Messungen) -> CLANKI_FRONT_HFOV={hfov:.0f}"
          if hfov else "Zu wenige Messungen abseits der Bildmitte, nochmal mit mehr Seitenweg.", flush=True)
    robot.stop()


if __name__ == "__main__" and sys.argv[1:2] == ["fov"]:
    measure_fov()
elif __name__ == "__main__" and sys.argv[1:2] == ["live"]:
    live(sys.argv[2:])
elif __name__ == "__main__":
    # Selbsttest der Abstands-Fusion (ohne Hardware)
    from lidar import to_bins
    scan = to_bins([(15, 358.0, 1200), (15, 2.0, 1250), (15, 90.0, 400)])  # Person ~vorn in 1,2 m, Wand rechts
    assert abs(fuse(0.0, 3.0, scan) - 1.2) < 1e-9          # LiDAR schlägt die grobe Kameraschätzung
    assert fuse(math.radians(45), 3.0, scan) == 3.0        # dort kein Echo -> Kameraschätzung
    assert abs(fuse(math.radians(-90), 3.0, scan) - 0.4) < 1e-9
    # Sichtfeld-Schätzung: 110°-Kamera, Person am halben Bildrand rechts = -27,5°
    s110 = [(x, math.radians(x * 55)) for x in (-0.9, -0.5, -0.3, 0.1, 0.4, 0.8)]
    assert abs(fit_hfov(s110) - 110) < 1e-6
    assert fit_hfov([(0.1, 0.05)]) is None
    print("ok")
