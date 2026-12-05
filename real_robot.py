"""Der echte Roboter hinter dem Robot-Vertrag (robot.py).

Echt: LiDAR (lidar.py), Person = Richtung aus der Vorderkamera + Abstand aus dem LiDAR,
Werkzeuge aus der Tischkamera. Platzhalter bis die Hardware da ist: Fahrbasis, Tisch, Arm
(protokollieren nur und tun so, als bräuchten sie Zeit, damit die Ablaufsteuerung normal läuft).
"""
import collections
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
CALIB_FRONT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib_front.json")  # aus `calibrate`
FRONT_OFFSET = 0.0  # Grad; Verdrehung Kamera gegen LiDAR (links positiv), kommt aus calib_front.json
PERSON_STALE = 0.5   # s; ältere Personenerkennung zählt nicht
FUSE_WIDTH = math.radians(10)  # Kalibrierknopf: LiDAR-Sektor um die Kamera-Richtung, aus dem der Abstand kommt


def fuse(bearing, cam_dist, scan, width=FUSE_WIDTH, ratio=2.0):
    """Abstand zur Person: LiDAR in Kamera-Richtung (genau), aber nur Echos, die grob zur Kameraschätzung
    passen (Faktor ratio). Sonst stand etwas zwischen Roboter und Person -> grobe Kameraschätzung."""
    near = [d for a, d in scan if abs(math.remainder(a - bearing, 2 * math.pi)) <= width / 2
            and cam_dist / ratio <= d <= cam_dist * ratio]
    return min(near) if near else cam_dist


def load_front_calib():
    """calib_front.json (Sichtfeld, Verdrehung, Abstandsfaktor) übernehmen, falls vorhanden."""
    global FRONT_HFOV, FRONT_OFFSET
    import json
    import vision
    if os.path.exists(CALIB_FRONT):
        c = json.load(open(CALIB_FRONT))
        FRONT_HFOV, FRONT_OFFSET, vision.PERSON_K = c["hfov"], c["offset"], c["person_k"]
        log(f"Kalibrierung geladen: Sichtfeld {FRONT_HFOV:.0f}°, Verdrehung {FRONT_OFFSET:+.1f}°, "
            f"Abstandsfaktor {vision.PERSON_K:.2f}")


PICK_OFFSET = [0.0, 0.0]  # mm (x vom Arm weg, y nach links): Korrektur fürs Greifen, aus calib.json


def load_table_height():
    """Tischhöhe aus calib.json (Arm einmessen) an den Arm-Treiber geben."""
    import json
    import roarm
    import vision
    if os.path.exists(vision.CALIB):
        c = json.load(open(vision.CALIB))
        PICK_OFFSET[:] = c.get("pick_offset_mm", [0.0, 0.0])
        roarm.GRAB_TABLE = c.get("grab_table_mm", roarm.GRAB_TABLE)
        z = c.get("z_table_mm")
        if z is not None:
            roarm.set_table_height(z)
            log(f"Tischhöhe {z:.0f} mm: greift bei {roarm.Z_GRAB:.0f} mm, fährt an bei {roarm.Z_ABOVE:.0f} mm")


def log(text):
    print(f"[robot] {text}", file=sys.stderr, flush=True)


class RealRobot:
    def __init__(self, lidar=None):
        from lidar import Lidar
        load_front_calib()
        self.lidar = lidar or Lidar()
        self.arm_dev = None
        if not lidar:
            try:
                import roarm
                self.arm_dev = roarm.find_port(exclude=[self.lidar.port])
            except Exception as e:
                log(f"RoArm-Suche: {e}")
            log(f"RoArm an {self.arm_dev.s.port}" if self.arm_dev else "Kein RoArm gefunden, Arm bleibt Platzhalter")
            load_table_height()
        self.level, self.arm, self.holding = "low", "home", None
        self.v = self.w = 0.0
        self._busy_until = 0.0
        self._person, self._person_stamp = None, 0.0
        self._front = self._table = None
        self._table_lock = threading.Lock()
        self._detect_lock = threading.Lock()
        self.table_frame = None
        self.table_watchers = 0  # offene /table-Streams; nur dann läuft die teure Erkennung für die Anzeige
        self.front_view = None
        self.table_dets = []
        threading.Thread(target=self._watch_front, daemon=True).start()
        from slam import Slam
        self.slam = Slam()
        self._goal = None  # (x, y, zeitpunkt) in der Karte, von route()
        threading.Thread(target=self._map, daemon=True).start()

    # --- Wahrnehmung (echt) ---
    def scan(self):
        return self.lidar.scan()

    def person(self):
        if self._person is None or time.monotonic() - self._person_stamp > PERSON_STALE:
            return None
        bearing, cam_dist = self._person
        bearing += math.radians(FRONT_OFFSET)
        return bearing, fuse(bearing, cam_dist, self.scan())

    def tools(self):
        """Tischkamera auf Anfrage (~1–2 s auf dem Pi): name -> (x, y) in Arm-Koordinaten."""
        try:
            v, grab = self.table_source()
            frame = grab()
            with self._detect_lock:  # Stream-Auffrischung, Anfragen und Anlernen teilen sich das Modell
                all_dets = v.detect(frame)
            self.table_dets, self.table_frame = all_dets, frame  # Anzeige zeigt alles, auch "unknown"
            dets = [d for d in all_dets if d["name"] in TOOLS]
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

    def _map(self):
        """Jeden neuen LiDAR-Scan in die Karte: Selbstortung (slam.py)."""
        last = -1
        while True:
            if self.lidar.count != last:
                last = self.lidar.count
                try:
                    slam = self.slam  # /map/reset kann die Karte zwischendurch austauschen
                    slam.update(list(self.lidar.points), person=self.person())  # Person ist keine Wand
                    if self._goal and time.monotonic() - self._goal[2] < 1.0:
                        slam.plan(self._goal[:2])
                    else:
                        slam.route = []
                except Exception as e:
                    log(f"Karte: {e}")
            time.sleep(0.02)

    def pose(self):
        """(x, y, theta) in der Karte; Start = (0, 0, 0)."""
        return self.slam.pose

    def route(self, bearing, dist):
        """Ziel (winkel, distanz) im Roboter -> Richtung entlang des Wegs auf der Karte (A* in slam.py).
        Geplant wird im Karten-Thread; solange noch kein Weg da ist: direkt aufs Ziel."""
        x, y, th = self.slam.pose
        self._goal = (x + dist * math.cos(th + bearing), y + dist * math.sin(th + bearing), time.monotonic())
        h = self.slam.heading()
        return bearing if h is None else h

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
        self._arm_job(lambda a: a.pick(x * 1000 + PICK_OFFSET[0], y * 1000 + PICK_OFFSET[1]), 2.5)

    def arm_handover(self):
        log("Arm reicht rüber")
        self.arm = "handover"
        self._arm_job(lambda a: a.handover(), 1.5)

    def arm_release(self):
        log("Greifer auf, Arm in Ruhepose")
        self.holding, self.arm = None, "home"
        self._arm_job(lambda a: a.release(), 1.5)

    def _arm_job(self, job, fake_seconds):
        """Echter Arm: Bewegung im Hintergrund, busy() bis fertig. Ohne Arm: so tun als ob."""
        if not self.arm_dev:
            self._hold(fake_seconds)
            return
        self._busy_until = float("inf")

        def run():
            try:
                job(self.arm_dev)
            except Exception as e:
                log(f"Arm-Fehler: {e}")
            finally:
                self._busy_until = 0.0
        threading.Thread(target=run, daemon=True).start()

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
    if CAL_STATUS["text"]:
        cv2.putText(img, CAL_STATUS["text"], (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 120, 255), 2)
    for i, line in enumerate(CHAT):  # Gespräch unten links
        cv2.putText(img, line[:60], (10, img.shape[0] - 20 - 28 * (len(CHAT) - 1 - i)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    draw_radar(img, scan, p)
    return img


TABLE_REFRESH = 3.0  # s; so oft läuft die (teure) Werkzeugerkennung für die Live-Anzeige


def compose_map(robot):
    """Karte mit eigener Position, Weg und Person (aus Kamera + LiDAR)."""
    import cv2
    img = robot.slam.image(person=robot.person())
    x, y, th = robot.pose()
    cv2.putText(img, f"x {x:+.2f} m  y {y:+.2f} m  {math.degrees(th):+.0f} Grad", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1)
    return img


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


TEACH = {}  # eingefrorenes Bild + Erkennungen fürs Anlernen im Browser
ARMCAL = {"pairs": [], "arm": None, "loose": False, "msg": ""}  # Arm einmessen: [(Pixel, Arm-mm)]


def armcal_image(robot):
    """Aktuelles Tischbild mit den schon geklickten Kreuzen."""
    import cv2
    img = robot.table_source()[1]().copy()
    for i, ((px, py), _) in enumerate(ARMCAL["pairs"]):
        cv2.drawMarker(img, (int(px), int(py)), (0, 0, 255), cv2.MARKER_CROSS, 30, 3)
        cv2.putText(img, str(i + 1), (int(px) + 10, int(py) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    return cv2.imencode(".jpg", img)[1].tobytes()


def armcal_action(robot, action, query):
    """Ein Schritt der Einmessung; -> Meldung. Reihenfolge je Kreuz: Arm drauf, übernehmen, im Bild klicken."""
    import json
    import cv2
    import numpy as np
    import roarm
    import vision
    arm = robot.arm_dev
    if arm is None:
        return "Kein Arm gefunden. USB stecken und Clanki neu starten."
    if action == "loose":
        arm.torque(False)
        ARMCAL["loose"] = True
        return "Motoren locker. Greiferspitze auf Kreuz %d führen." % (len(ARMCAL["pairs"]) + 1)
    if action == "arm":
        p = arm.position()
        if not p:
            return "Arm antwortet nicht."
        ARMCAL["arm"] = p
        return f"Arm bei x {p[0]:.0f}, y {p[1]:.0f}, z {p[2]:.0f} mm übernommen. Jetzt im Bild auf dasselbe Kreuz klicken."
    if action == "click":
        if ARMCAL["arm"] is None:
            return "Erst „Arm-Position übernehmen“, dann ins Bild klicken."
        ARMCAL["pairs"].append(((float(query["x"]), float(query["y"])), ARMCAL["arm"]))
        ARMCAL["arm"] = None
        if len(ARMCAL["pairs"]) < 4:
            return f"Kreuz {len(ARMCAL['pairs'])} gespeichert. Weiter mit Kreuz {len(ARMCAL['pairs']) + 1}."
        pix = [p for p, _ in ARMCAL["pairs"]]
        arm_xy = [(a[0] / 1000, a[1] / 1000) for _, a in ARMCAL["pairs"]]  # Robot-Vertrag: Meter
        H, _ = cv2.findHomography(np.float32(pix), np.float32(arm_xy))
        if H is None:
            ARMCAL["pairs"] = []
            return "Rechnung ging nicht (Kreuze auf einer Linie?). Bitte neu, Kreuze weit auseinander."
        z_table = float(np.mean([a[2] for _, a in ARMCAL["pairs"]]))
        # Rückprobe: wie weit liegen die 4 Kreuze nach der Umrechnung daneben?
        err = max(math.dist(vision.to_table(H, p), a) for p, a in zip(pix, arm_xy)) * 1000
        json.dump({"H": H.tolist(), "pixels": pix, "arm_mm": [a for _, a in ARMCAL["pairs"]], "z_table_mm": z_table},
                  open(vision.CALIB, "w"), indent=1)
        v = robot.table_source()[0]
        v.H, v.roi = vision.load_calib()
        roarm.set_table_height(z_table)
        arm.torque(True)
        ARMCAL.update(pairs=[], loose=False)
        return (f"Fertig: Tischhöhe {z_table:.0f} mm, Abweichung an den Kreuzen höchstens {err:.1f} mm. "
                "Motoren wieder fest. Gespeichert in calib.json.")
    if action == "reset":
        arm.torque(True)
        ARMCAL.update(pairs=[], arm=None, loose=False)
        return "Abgebrochen, Motoren wieder fest."
    return ""


ARMTEST = {"msg": "", "running": False}


def _grab_table():
    import roarm
    return roarm.GRAB_TABLE


def armtest_page(robot):
    tools = robot.tools() if robot.arm_dev else {}
    links = " ".join(f'<a href="/armtest/{n}" style="color:#8f8;font-size:1.2em">{n}</a>' for n in tools) or \
        "keine Werkzeuge erkannt (im Bereich der 4 Kreuze?)"
    return f"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>Greiftest</title><body style="margin:0;padding:8px;background:#111;color:#ddd;font-family:sans-serif">
<h3>Greiftest</h3><p style="color:#ff8">{ARMTEST["msg"]}</p>
<p>Clanki greift das Werkzeug, hebt es an, legt es an derselben Stelle ab und fährt in die Grundstellung.
<b>Neben dem Arm bleiben</b>, notfalls Strom am Arm trennen.</p><p>{links}</p>
<form action="/armtest/offset">Versatz beim Greifen (mm): vom Arm weg
<input name=dx size=4 value="{PICK_OFFSET[0]:.0f}"> nach links <input name=dy size=4 value="{PICK_OFFSET[1]:.0f}">
Greifhöhe über dem Tisch <input name=dz size=4 value="{_grab_table():.0f}">
<button>speichern</button> <small>Greift er zu weit links, dy verkleinern (z. B. -20); zu weit vorn, dx verkleinern;
zu hoch, Greifhöhe verkleinern.</small></form>
<img src="/table" style="max-width:100%"><p><a href="/armtest" style="color:#aaa">neu erkennen</a> ·
<a href="/" style="color:#aaa">zum Stream</a></p>"""


def armtest_run(robot, name):
    if robot.arm_dev is None:
        return "Kein Arm gefunden."
    if ARMTEST["running"]:
        return "Läuft schon."
    pos = robot.tools().get(name)
    if pos is None:
        return f"{name} gerade nicht erkannt."
    x, y = pos[0] * 1000 + PICK_OFFSET[0], pos[1] * 1000 + PICK_OFFSET[1]

    def run():
        ARMTEST["running"] = True
        try:
            a = robot.arm_dev
            a.pick(x, y)
            time.sleep(1.0)
            a.place(x, y)
            a.home()
            ARMTEST["msg"] = f"Fertig: {name} bei x {x:.0f}, y {y:.0f} mm gegriffen und abgelegt."
        except Exception as e:
            ARMTEST["msg"] = f"Arm-Fehler: {e}"
        finally:
            ARMTEST["running"] = False
    threading.Thread(target=run, daemon=True).start()
    return f"Greife {name} bei x {x:.0f}, y {y:.0f} mm …"


def armcal_page():
    n = len(ARMCAL["pairs"]) + 1
    loose = ('<p><a href="/armcal/loose" style="color:#f88;font-size:1.2em">Motoren locker</a> '
             '<b>Vorher den Arm festhalten, er fällt sonst herunter!</b></p>') if not ARMCAL["loose"] else ""
    return f"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>Arm einmessen</title><body style="margin:0;padding:8px;background:#111;color:#ddd;font-family:sans-serif">
<h3>Arm einmessen: Kreuz {min(n, 4)} von 4</h3>
<p style="color:#ff8">{ARMCAL["msg"]}</p>{loose}
<p>1. Greiferspitze genau auf Kreuz {min(n, 4)} führen &nbsp; 2. <a href="/armcal/arm" style="color:#8f8;font-size:1.2em">Arm-Position übernehmen</a>
&nbsp; 3. im Bild auf dasselbe Kreuz klicken</p>
<img src="/armcal.jpg?{n}" style="max-width:100%;cursor:crosshair" onclick="var r=this.getBoundingClientRect();
location='/armcal/click?x='+Math.round((event.clientX-r.left)*this.naturalWidth/r.width)+'&y='+Math.round((event.clientY-r.top)*this.naturalHeight/r.height)">
<p><a href="/armcal/reset" style="color:#aaa">abbrechen / neu anfangen</a> · <a href="/" style="color:#aaa">zum Stream</a></p>"""


def teach_snapshot(robot):
    """Aktuelles Tischbild einfrieren; -> JPEG mit nummerierten Umrissen."""
    import cv2
    robot.tools()  # frische Erkennung
    frame, dets = robot.table_frame, robot.table_dets
    TEACH.update(frame=frame, dets=dets)
    img = frame.copy()
    for i, d in enumerate(dets):
        cv2.polylines(img, [d["poly"].astype("int32")], True, (0, 200, 0), 2)
        x, y = map(int, d["center"])
        cv2.putText(img, str(i + 1), (x - 8, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 255), 3)
    TEACH["jpg"] = cv2.imencode(".jpg", img)[1].tobytes()


def teach_page():
    rows = "".join(
        f'<p>{i + 1}: <select name="{i}"><option value="">ignorieren</option>'
        + "".join(f'<option{" selected" if t == d["name"] else ""}>{t}</option>' for t in TOOLS)
        + f'</select> <small>erkannt: {d["name"]} {d["conf"]:.2f}</small></p>'
        for i, d in enumerate(TEACH.get("dets", [])))
    return f"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>Clanki anlernen</title><body style="margin:0;padding:8px;background:#111;color:#ddd;font-family:sans-serif">
<p>Jedes Teil mit dem richtigen Namen versehen, dann speichern. Falsch erkannte Teile korrigieren,
Hände oder Fremdes auf „ignorieren“. Am besten mehrmals mit anders hingelegten Werkzeugen.</p>
<img src="/teach.jpg" style="max-width:100%"><form method=post action="/teach">{rows}
<button style="font-size:1.2em">Vorlagen speichern</button> <a href="/" style="color:#aaa">abbrechen</a></form>"""


def teach_save(robot, form):
    """Formular -> neue Vorlagen; die Erkennung nutzt sie sofort. -> Text fürs Ergebnis."""
    import numpy as np
    import table
    items = [(TEACH["frame"], d["poly"].astype("int32").reshape(-1, 1, 2), form[str(i)])
             for i, d in enumerate(TEACH.get("dets", [])) if form.get(str(i)) in TOOLS]
    if not items:
        return "Nichts ausgewählt, nichts gespeichert."
    finder = robot.table_source()[0].tool_finder
    with robot._detect_lock:
        counts = table.save_refs(items, embed=finder.embed)
        finder.refs = np.load(table.REFS)
    return f"Gespeichert: {len(items)} Vorlagen. Bestand: " + ", ".join(f"{n} {c}x" for n, c in counts.items())


PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>Clanki</title><body style="margin:0;background:#111;color:#ddd;font-family:sans-serif">
<div style="display:flex;flex-wrap:wrap;gap:8px;padding:8px">
<figure style="margin:0;flex:1 1 480px"><figcaption>Vorn</figcaption><img src="/front" style="width:100%"></figure>
<figure style="margin:0;flex:1 1 480px"><figcaption>Tisch</figcaption><img src="/table" style="width:100%"></figure>
<figure style="margin:0;flex:1 1 360px"><figcaption>Karte (<a href="/map/reset" style="color:#aaa">neu anfangen</a>)</figcaption>
<img src="/map" style="width:100%;image-rendering:pixelated"></figure>
</div><p style="padding:0 8px"><a href="/wake" style="color:#ff8;font-size:1.3em">Clanki ansprechen</a> ·
<a href="/calibrate" style="color:#f8f">Kalibrierung starten</a>
(25 s in 1,5–3 m Abstand quer vor dem Roboter gehen, sonst niemand im Bild)
· <a href="/teach" style="color:#8f8">Werkzeuge anlernen</a> · <a href="/armcal" style="color:#8cf">Arm einmessen</a> · <a href="/armtest" style="color:#8cf">Greiftest</a></p>"""


def serve(robot, port, wake=None):
    """MJPEG-Stream von compose() unter http://<pi>:port/ (im Browser öffnen)."""
    import cv2
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Stream(BaseHTTPRequestHandler):
        def do_GET(self):
            from urllib.parse import parse_qs, urlparse
            url = urlparse(self.path)
            if url.path.startswith("/armcal"):
                if url.path == "/armcal.jpg":
                    body, kind = armcal_image(robot), "image/jpeg"
                elif url.path == "/armcal":
                    body, kind = armcal_page().encode(), "text/html; charset=utf-8"
                else:  # /armcal/<schritt>: ausführen, dann zurück zur Seite
                    ARMCAL["msg"] = armcal_action(robot, url.path.split("/")[-1],
                                                  {k: v[0] for k, v in parse_qs(url.query).items()})
                    self.send_response(303)
                    self.send_header("Location", "/armcal")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.end_headers()
                self.wfile.write(body)
                return
            if url.path == "/armtest/offset":  # Versatz speichern (calib.json) und sofort nutzen
                import json
                import vision
                q = {k: v[0] for k, v in parse_qs(url.query).items()}
                try:
                    import roarm
                    PICK_OFFSET[:] = [float(q.get("dx", 0)), float(q.get("dy", 0))]
                    c = json.load(open(vision.CALIB)) if os.path.exists(vision.CALIB) else {}
                    c["pick_offset_mm"] = PICK_OFFSET
                    if "dz" in q:
                        roarm.GRAB_TABLE = c["grab_table_mm"] = float(q["dz"])
                        if "z_table_mm" in c:
                            roarm.set_table_height(c["z_table_mm"])
                    json.dump(c, open(vision.CALIB, "w"), indent=1)
                    ARMTEST["msg"] = (f"Gespeichert: {PICK_OFFSET[0]:+.0f} mm weg, {PICK_OFFSET[1]:+.0f} mm links, "
                                      f"Greifhöhe {roarm.GRAB_TABLE:.0f} mm über dem Tisch (z {roarm.Z_GRAB:.0f}).")
                except ValueError:
                    ARMTEST["msg"] = "Versatz: bitte Zahlen in mm."
                self.send_response(303)
                self.send_header("Location", "/armtest")
                self.end_headers()
                return
            if url.path.startswith("/armtest"):
                name = url.path[len("/armtest/"):]
                if name:
                    ARMTEST["msg"] = armtest_run(robot, name)
                    self.send_response(303)
                    self.send_header("Location", "/armtest")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(armtest_page(robot).encode())
                return
            if self.path == "/wake" and wake:  # wie das Wake-Word, für laute Umgebungen
                wake()
                self.send_response(303)
                self.send_header("Location", "/")
                self.end_headers()
                return
            if self.path == "/calibrate":  # Kalibrierung im laufenden Stream starten
                if not CAL_STATUS["text"].startswith("Kalibrierung: noch"):
                    CAL_STATUS["text"] = "Kalibrierung startet"
                    threading.Thread(target=calibrate, args=(robot,), daemon=True).start()
                self.send_response(303)
                self.send_header("Location", "/")
                self.end_headers()
                return
            if self.path in ("/teach", "/teach.jpg"):
                if self.path == "/teach.jpg":  # das beim Seitenaufruf eingefrorene Bild
                    body, kind = TEACH.get("jpg", b""), "image/jpeg"
                else:  # Seite und Bild aus demselben eingefrorenen Moment
                    teach_snapshot(robot)
                    body, kind = teach_page().encode(), "text/html; charset=utf-8"
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/map/reset":  # neue Karte, aktuelle Stelle wird (0, 0)
                from slam import Slam
                robot.slam = Slam()
                self.send_response(303)
                self.send_header("Location", "/")
                self.end_headers()
                return
            view = {"/front": compose, "/table": compose_table, "/map": compose_map}.get(self.path)
            if view is None:  # Übersichtsseite mit beiden Bildern
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(PAGE.encode())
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

        def do_POST(self):
            from urllib.parse import parse_qs
            form = {k: v[0] for k, v in parse_qs(self.rfile.read(int(self.headers["Content-Length"])).decode()).items()}
            msg = teach_save(robot, form) if self.path == "/teach" else "?"
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(f'<meta charset=utf-8><body style="background:#111;color:#ddd;font-family:sans-serif;'
                             f'padding:8px"><p>{msg}</p><p><a href="/teach" style="color:#8f8">nochmal</a> · '
                             f'<a href="/" style="color:#aaa">zum Stream</a></p>'.encode())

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


def person_in_scan(scan, background, guess, window=math.radians(30), margin=0.85, lo=0.5):
    """(winkel, distanz) des LiDAR-Sektors nahe guess, der deutlich näher als der Hintergrund ist
    (dort steht die Person, nicht Möbel/Wand); der Richtung nach nächstgelegene Kandidat, sonst None."""
    hits = [(abs(math.remainder(a - guess, 2 * math.pi)), a, d) for (a, d), (_, bg) in zip(scan, background)
            if lo <= d < bg * margin and abs(math.remainder(a - guess, 2 * math.pi)) <= window]
    return (min(hits)[1], min(hits)[2]) if hits else None


def background_of(scans):
    """Hintergrund je Sektor = Median über alle Scans (die Person bewegt sich, Möbel nicht)."""
    return [(scans[0][i][0], sorted(s[i][1] for s in scans)[len(scans) // 2]) for i in range(len(scans[0]))]


def fit_front(samples, outlier_deg=8.0):
    """[(x im Bild -1..1 links +, Boxhöhe/Bildhöhe, LiDAR-Winkel rad, LiDAR-Abstand m)]
    -> (Sichtfeld °, Verdrehung °, Abstandsfaktor) per Ausgleichsgerade winkel = k·x + b; None bei zu wenig Daten.
    Ausreißer (Fehlzuordnungen) über outlier_deg werden nach einer ersten Anpassung verworfen."""
    kept = list(samples)
    while (fit := _fit_line(kept)) is not None:
        k, b = fit[0] / 2, fit[1]
        resid = [abs(math.degrees(s[2]) - (k * s[0] + b)) for s in kept]
        worst = max(range(len(kept)), key=resid.__getitem__)
        if resid[worst] <= outlier_deg:
            return fit
        kept.pop(worst)  # schlechtesten Punkt verwerfen, neu anpassen
    return None


def _fit_line(samples):
    xs = [x for x, *_ in samples]
    if len(samples) < 8 or max(xs) - min(xs) < 0.8:
        return None
    n, mx = len(samples), sum(xs) / len(samples)
    ys = [math.degrees(a) for _, _, a, _ in samples]
    my = sum(ys) / n
    k = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    ks = sorted(d * h for _, h, _, d in samples)
    return 2 * k, my - k * mx, ks[n // 2]


CAL_STATUS = {"text": ""}  # für die Einblendung im Stream
CHAT = collections.deque(maxlen=4)  # letzte Gesprächszeilen (Du/Clanki) für die Einblendung


def calibrate(robot=None, seconds=25):
    """Person läuft in 1,5–3 m quer vor dem Roboter: misst Sichtfeld, Verdrehung Kamera/LiDAR und Abstandsfaktor.
    Mit robot läuft es im laufenden Stream (Ergebnis gilt sofort), sonst eigenständig."""
    global FRONT_HFOV, FRONT_OFFSET
    import json
    import vision
    own = robot is None
    robot, raw, samples, end = robot or RealRobot(), [], [], time.monotonic() + seconds
    print(f"{seconds} s: in 1,5–3 m Abstand langsam von ganz links nach ganz rechts gehen (gern auch zurück), "
          "sonst niemand im Bild.", flush=True)
    while time.monotonic() < end:
        time.sleep(0.15)
        view = robot.front_view
        if not view:
            continue
        frame, dets, _ = view
        people = [d for d in dets if d["name"] == "person"]
        if len(people) != 1:  # bei mehreren Personen ist die Zuordnung zum LiDAR unsicher
            continue
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = people[0]["box"]
        x = -((x1 + x2) / 2 - w / 2) / (w / 2)  # links positiv, wie der LiDAR
        if y1 < 2 or y2 > h - 2:  # angeschnittene Person: Boxhöhe taugt nicht für den Abstand
            continue
        raw.append((float(x), float((y2 - y1) / h), robot.scan()))
        CAL_STATUS["text"] = f"Kalibrierung: noch {end - time.monotonic():.0f} s, {len(raw)} Bilder"
    # Zuordnung erst hinterher: der Hintergrund (Möbel, Wände) ergibt sich aus allen Scans zusammen
    background = background_of([sc for *_, sc in raw]) if raw else []
    for x, hf, sc in raw:
        m = person_in_scan(sc, background, math.radians(x * FRONT_HFOV / 2 + FRONT_OFFSET))
        if m:
            samples.append((x, hf, *m))
            print(f"  Bild {x:+.2f}  LiDAR {math.degrees(m[0]):+5.1f}° {m[1]:.2f} m", flush=True)
    if own:
        robot.stop()
    fit = fit_front(samples)
    if not fit:
        CAL_STATUS["text"] = f"Kalibrierung: zu wenig Messungen ({len(samples)}), nochmal"
        print(CAL_STATUS["text"], flush=True)
        return
    FRONT_HFOV, FRONT_OFFSET, vision.PERSON_K = map(float, fit)  # Hailo liefert NumPy-Zahlen, json will float
    vision.CAM_HFOV = math.radians(FRONT_HFOV)
    json.dump({"hfov": FRONT_HFOV, "offset": FRONT_OFFSET, "person_k": vision.PERSON_K}, open(CALIB_FRONT, "w"), indent=1)
    CAL_STATUS["text"] = (f"Kalibriert: Sichtfeld {FRONT_HFOV:.0f} Grad, Verdrehung {FRONT_OFFSET:+.1f} Grad, "
                          f"Abstandsfaktor {vision.PERSON_K:.2f} ({len(samples)} Messungen)")
    print(CAL_STATUS["text"], flush=True)


if __name__ == "__main__" and sys.argv[1:2] == ["calibrate"]:
    calibrate()
elif __name__ == "__main__" and sys.argv[1:2] == ["live"]:
    live(sys.argv[2:])
elif __name__ == "__main__":
    # Selbsttest der Abstands-Fusion (ohne Hardware)
    from lidar import to_bins
    scan = to_bins([(15, 358.0, 1200), (15, 2.0, 1250), (15, 90.0, 400)])  # Person ~vorn in 1,2 m, Wand rechts
    assert abs(fuse(0.0, 2.0, scan) - 1.2) < 1e-9          # LiDAR schlägt die grobe Kameraschätzung
    assert fuse(math.radians(45), 3.0, scan) == 3.0        # dort kein Echo -> Kameraschätzung
    assert abs(fuse(math.radians(-90), 0.6, scan) - 0.4) < 1e-9
    assert fuse(0.0, 6.0, scan) == 6.0                     # 1,2 m passt nicht zu ~6 m: Hindernis davor, ignorieren
    # Kalibrierung: 100°-Kamera, 4° verdreht, Person 1 m hoch im Bild bei Abstand 1/0,5 = 2 m -> Faktor 1,0
    samples = [(x, 0.5, math.radians(x * 50 + 4), 2.0) for x in (-0.9, -0.6, -0.2, 0.1, 0.4, 0.7, 0.8, 0.95)]
    hfov, offset, k = fit_front(samples)
    assert abs(hfov - 100) < 1e-6 and abs(offset - 4) < 1e-6 and abs(k - 1.0) < 1e-9
    assert fit_front(samples[:3]) is None
    bad = samples + [(0.5, 0.5, math.radians(-27.5), 2.9), (-0.3, 0.5, math.radians(-27.5), 2.9)]  # Möbel erwischt
    assert abs(fit_front(bad)[0] - 100) < 1e-6
    # Person vor Möbeln: Hintergrund 3 m überall, Person bei +20° in 1,5 m, Möbel bei -27,5° immer 2,9 m
    furniture = to_bins([(15, 27.5, 2900)] + [(15, d, 3000) for d in range(0, 360, 5) if d not in (25, 30)])
    with_person = to_bins([(15, 340.0, 1500), (15, 27.5, 2900)] + [(15, d, 3000) for d in range(0, 360, 5) if d not in (25, 30, 340)])
    bg = background_of([furniture, furniture, with_person])
    a, d = person_in_scan(with_person, bg, math.radians(-10))
    assert abs(math.degrees(a) - 20) <= 2.5 and d == 1.5, (math.degrees(a), d)  # Sektor 17,5° oder 22,5°
    print("ok")
