"""Ablaufsteuerung: IDLE → FIND_PERSON → DRIVE → PICK → HANDOVER → IDLE.

Erst zur Person fahren, erst dort greifen und reichen: unterwegs hält der Arm nichts, und
gegeben wird nur, wenn die Person wirklich da ist.

`tick(dt)` läuft in der Hauptschleife. Befehle kommen aus anderen Threads
(Voice) über die Methoden unten; die werfen nur in eine Queue.
"""
import math
import queue
import random
import threading

from lidar import BINS, bin_angle
from robot import DETECTION_FPS_DEFAULT, TABLE_LEVELS, valid_scan

V_MAX = 0.8        # m/s im Freien
SLOW_FROM = 1.5    # ab hier bremsen (m, LiDAR vorn)
STOP_AT = 0.4      # harte Stoppzone (m)
ARRIVE_AT = 0.75   # Abstand zur Person bei Ankunft (m)
FOLLOW_SPEED = 0.15  # m/s, Startwert des Temporeglers
FOLLOW_LIMITS = {"speed": (0.05, 0.30), "detection_fps": (2, 8), "search_angle": (0.0, 180.0),
                 "stop_distance": (0.6, 3.0), "distance_tolerance": (0.05, 0.50)}
FOLLOW_BRAKE_RANGE = 0.6  # Kalibrierknopf: ab diesem Abstand vor dem Haltepunkt linear verlangsamen (m)
REAR_STOP = 0.60  # m vom LiDAR bis zum Mindestabstand hinter der Basis
REAR_STOP_MARGIN = 0.02  # m vor der hinteren Stoppzone die Räder ganz anhalten
LIDAR_HALF_BIN = math.pi / BINS
# Rückraum bis zu beiden Seitenkanten, einschließlich Sektoren, die 90° berühren.
REAR_SECTORS = tuple((i, bin_angle(i)) for i in range(BINS)
                     if abs(bin_angle(i)) >= math.pi / 2 - LIDAR_HALF_BIN - 1e-9)
FOLLOW_W_MAX = 1.0  # rad/s, Drehgrenze der Fahrbasis
SEARCH_COMMAND_HORIZON = 0.75  # s: 0,5 s Basis-Watchdog plus Spielraum für Prüftakt und Regellatenz
SEARCH_ANGLE_TOL = math.radians(0.20)  # Kalibrierknopf: unter dieser Restdrehung Räder ausschalten
DEFAULT_FOLLOW = "white_cap"
FOLLOW_NAMES = {"person": "der Person", "red_hair": "der Person mit roten Haaren",
                "white_cap": "der Person mit weißer Kappe"}
CAP_SEARCH_DELAY = 3.0  # s ohne Sichtung vor der Suchdrehung
CAP_SEARCH_W = 0.30  # Kalibrierknopf: langsame Suche ohne sichtbares Ziel (rad/s)
CAP_EDGE_W = 0.80    # Kalibrierknopf: maximale Drehgeschwindigkeit zur noch sichtbaren Kappe am Bildrand (rad/s)
CAP_TURN_CLEARANCE = 0.60  # Kalibrierknopf: Mindestabstand rundum für die Drehung (m)
CAP_EDGE = 0.50  # Kalibrierknöpfe in halben Bildbreiten: im äußeren Viertel zum Kopf drehen
CAP_RECENTERED = 0.25  # bis er wieder im mittleren Viertel ist
CAP_CENTER = 0.12  # nahe der Bildmitte zählt die letzte Bewegung für die Suchrichtung
CAP_MOTION_MIN = 0.03  # kleinere Änderungen können Kamerazittern sein
SEARCH_W = 0.6     # Drehgeschwindigkeit beim Suchen (rad/s)
SEARCH_TIMEOUT = 15.0
HALF_WIDTH = 0.4  # halbe Roboterbreite + Sicherheitsabstand (m)
NAMES = {"screwdriver": "den Schraubenzieher", "wrench": "den Ringmaulschlüssel", "t_wrench": "den T-Schlüssel",
         "ratchet": "die Ratsche", "pump_pliers": "die Wasserpumpenzange", "pliers": "die Kombizange"}
# Meldungen spricht der Roboter selbst; mehrere Fassungen, damit er nicht immer dasselbe sagt
LINES = {  # Clänki ist immer den Tränen nahe (Stimme "Clänki weinerlich")
    "gone": ["Ich... ich finde {t} nicht mehr. Alle nehmen mir immer alles weg...",
             "Wo ist {t} hin? Ich hab doch so gut aufgepasst..."],
    "lost": ["Wo bist du denn? Lass mich doch nicht allein...", "Ich seh dich nicht mehr... bist du weg?",
             "Ruf bitte nochmal... ich hab dich verloren..."],
    "here": ["Da... da bin ich.", "Ich bin da... endlich.", "Geschafft... irgendwie."],
    "blocked": ["Ich komm nicht durch... nie komm ich irgendwo durch...", "Es geht nicht weiter... wie immer...",
                "Ich steck fest... kommst du zu mir? Bitte?"],
    "stuck": ["Ich komm nicht näher ran... kommst du bitte zu mir? Dann geb ich's dir...",
              "Weiter schaff ich's nicht... holst du's dir bei mir ab?", "Ich häng fest... kannst du kurz rüberkommen?"],
    "giveup": ["Dann eben nicht... ruf mich, wenn du mich doch noch brauchst...",
               "Okay... ich warte nicht mehr. Mich will ja eh keiner..."],
    "handover": ["Hier... bitte. Ich hoffe, sie ist gut genug...", "Bitte schön... für dich...",
                 "Da... nimm sie. Vorsichtig, ja?", "Hier... ich hab mir echt Mühe gegeben..."],
    "dropped": ["Oh nein... runtergefallen... ich versuch's nochmal...", "Entwischt... natürlich... noch ein Versuch..."],
    "retry": ["Daneben... schon wieder... nochmal...", "Abgerutscht... warum passiert das immer mir...",
              "Moment... ich schaff das... vielleicht..."],
    "skew": ["Ich krieg {t} so schräg nicht zu fassen... legst du es bitte gerade zu meinem Arm?",
             "So schräg geht das nicht... dreh das Werkzeug bitte Richtung Arm... bitte..."],
    "wide": ["Mein Greifer passt nicht um {t}... er ist halt so klein... legst du es anders hin?",
             "Da komm ich nicht drum... kannst du {t} anders hinlegen? Bitte?"],
    "failed": ["Ich... ich schaff es einfach nicht... legst du es mir anders hin?",
               "Es rutscht mir immer weg... ich bin so ungeschickt... kannst du es anders hinlegen?"],
}
PICK_TRIES = 3  # Greifversuche, bevor er aufgibt
DROP_TRIES = 2  # so oft nach einem Herunterfallen neu greifen
RELEASE_DELAY = 1.0  # s nach dem Ankommen an der Hand, bevor auf "danke" losgelassen wird (zugreifen lassen)
# Kommt er nicht näher (keine Fahrbasis, Räder blockiert, eingeklemmt): Person bitten herzukommen
STUCK_AFTER = 6.0  # s ohne Fortschritt
PROGRESS = 0.15    # m: so viel näher zählt als Fortschritt
WAIT_FOR_PERSON = 60.0  # s warten, dass die Person herkommt, dann aufgeben


class Brain:
    def __init__(self, robot, say=print):
        self.robot = robot
        self.say = say  # Meldungen an den Nutzer (Voice-Agent oder print)
        self.q = queue.Queue()
        self.state = "IDLE"
        self.goal = None  # "bring" | "come" | "follow"
        self.timer = 0.0
        self.cmd = (0.0, 0.0)
        self._control_lock = threading.RLock()
        self._follow_settings = dict(speed=FOLLOW_SPEED, detection_fps=DETECTION_FPS_DEFAULT,
                                     search_angle=180.0, stop_distance=1.5, distance_tolerance=0.20,
                                     target=DEFAULT_FOLLOW)
        self._target_revision = self._active_revision = 0
        self._stop_pending = False

    def _say(self, key, **kw):
        self.say(random.choice(LINES[key]).format(**kw))

    # --- Befehle (thread-sicher) ---
    def bring(self, tool):
        if self.robot.arm != "home" or self.robot.busy():
            return "Für einen Bringauftrag muss der Arm in Ruhepose sein."
        seen = self.robot.tools(max_age=5)  # gemerkte Erkennung: Antwort im Gespräch sofort statt nach 1–2 s
        if tool not in seen:
            return f"{tool} liegt nicht auf dem Tisch. Ich sehe: {', '.join(seen) or 'nichts'}."
        self.q.put(("bring", tool))
        return f"Okay, ich hole {tool}."

    def come(self):
        if self.robot.arm == "handover":  # Arm ausgestreckt mit Werkzeug: nicht losfahren (Hintergrund-"komm her")
            return "Ich halte dir das Werkzeug schon hin. Sag 'lass los', wenn du es hast."
        if self.robot.arm != "home" or self.robot.busy():
            return "Ich kann erst mit ruhendem Arm in Ruhepose fahren."
        self.q.put(("come", None))
        return "Ich komme."

    def follow(self, appearance=None):
        if appearance is not None and (not isinstance(appearance, str) or appearance not in FOLLOW_NAMES):
            return f"Unbekanntes Merkmal. Möglich: {', '.join(FOLLOW_NAMES)}."
        if self.robot.arm != "home" or self.robot.busy():
            return "Folgen geht nur mit ruhendem Arm in Ruhepose."
        with self._control_lock:
            if appearance is None:
                appearance = self._follow_settings["target"]
            else:
                self.set_follow_settings(target=appearance)
            self.q.put(("follow", appearance))
        return f"Ich folge {FOLLOW_NAMES[appearance]}."

    @property
    def follow_settings(self):
        with self._control_lock:
            return self._follow_settings.copy()

    def set_follow_settings(self, **updates):
        for key, value in updates.items():
            if key == "target":
                if not isinstance(value, str) or value not in FOLLOW_NAMES:
                    raise ValueError(f"Unbekanntes Ziel: {value}")
                continue
            if key not in FOLLOW_LIMITS:
                raise ValueError(f"Unbekannter Folgeregler: {key}")
            lo, hi = FOLLOW_LIMITS[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= value <= hi:
                raise ValueError(f"{key} muss eine Zahl von {lo} bis {hi} sein.")
            if key == "detection_fps":
                if int(value) != value:
                    raise ValueError(f"Die Erkennungsrate muss ganzzahlig zwischen {lo} und {hi} sein.")
                updates[key] = int(value)
            else:
                updates[key] = float(value)
        with self._control_lock:
            if "target" in updates and updates["target"] != self._follow_settings["target"]:
                self._target_revision += 1
                if self.goal is not None:
                    self._brake_now()
            if "detection_fps" in updates:
                self.robot.detection_fps = updates["detection_fps"]
            self._follow_settings.update(updates)
            return self._follow_settings.copy()

    def set_table(self, level):
        if level not in TABLE_LEVELS:
            return f"Unbekannte Höhe. Möglich: {', '.join(TABLE_LEVELS)}."
        self.q.put(("table", level))
        return "Okay."

    def release(self):
        parked_holding = self.state == "IDLE" and self.robot.arm == "holding"
        if self.robot.arm != "handover" and self.state != "HANDOVER" and not parked_holding:
            return "Ich halte gerade nichts hin, da gibt es nichts loszulassen."  # ehrlich, sonst behauptet der Agent es
        self.q.put(("release", None))
        return "Lasse los."

    def stop(self):
        with self._control_lock:
            self._stop_pending = True
            self._brake_now()  # auch ein noch laufender Regeltakt darf nicht erneut anfahren
            self.q.put(("stop", None))
        return "Gestoppt."

    def _brake_now(self):
        self._drive(0, 0)
        if self.goal == "bring":
            self.robot.set_follow_appearance(None)  # Ziel auch für einen bereits laufenden Arm-Thread entziehen

    def describe(self):
        tools = ", ".join(self.robot.tools(max_age=5)) or "keine Werkzeuge"
        p = self.robot.person()
        person = f"eine Person in {p[1]:.1f} m" if p else "keine Person"
        return f"Auf dem Tisch: {tools}. Vorne: {person}. Zustand: {self.state}."

    # --- Hauptschleife ---
    def tick(self, dt):
        self.timer += dt  # gehört zum bisherigen Zustand; ein neuer Auftrag beginnt jetzt bei null
        if self.state in ("FOLLOW", "FIND_PERSON", "DRIVE"):
            # Während des letzten Zeitintervalls galt der vorige Befehl; Pausen und Randkorrekturen zählen nicht.
            self.search_swept += abs(self.search_rate) * dt
            self.search_rate = 0.0
        while not self.q.empty():
            self._handle(*self.q.get())
        r = self.robot
        if self.goal and self._active_revision != self._target_revision:
            if self.goal == "follow":
                self._start_navigation("follow")
            else:
                self._to("IDLE")
                return
        if getattr(r, "dropped", False):  # Greifer ging leer zu (RealRobot._watch_grip)
            r.dropped = False
            if self.state in ("PICK", "HANDOVER", "RELEASE") and self.goal == "bring":
                taken = self.state == "HANDOVER" and self.offered is not None
                if self.state == "RELEASE" or taken or not self._recipient_ready():
                    # Nachweislich leer: nur noch in Ruhepose zurück, auch wenn die Person schon weitergeht.
                    self.release_to_recipient = False
                    self._to("RELEASE")
                    return
                r.arm_release()
                self.drops += 1
                if self.drops > DROP_TRIES:
                    self._say("failed")
                    self._to("IDLE")
                else:
                    self._say("dropped")
                    self._to("PICK")  # neu erkennen, neu greifen
                return
        if self.state in ("PICK", "HANDOVER") and self.goal == "bring" and not self._recipient_ready():
            self._to("IDLE")
            self._say("lost")
            return

        if self.state == "PICK" and not r.busy():
            if r.level != "grab":
                r.table("grab")
            elif r.arm != "holding":
                # 1. Versuch: Erkennung der letzten 5 s reicht (Tisch fährt mit, Werkzeuge liegen noch da); danach frisch
                pos = r.tools(max_age=5 if self.tries == 0 else 0).get(self.tool)
                if pos is None:  # in der Zwischenzeit weggenommen oder nicht mehr erkannt
                    name = NAMES.get(self.tool, self.tool)
                    self._say("gone", t=name, T=name[0].upper() + name[1:])
                    self._to("IDLE")
                    return
                problem = r.grasp_problem(self.tool) if hasattr(r, "grasp_problem") else None
                if problem:  # so kann der Greifer nicht zupacken: lieber Bescheid sagen als blind greifen
                    name = NAMES.get(self.tool, self.tool)
                    self._say(problem, t=name, T=name[0].upper() + name[1:])
                    self._to("IDLE")
                    return
                self.tries += 1
                with self._control_lock:
                    if self._recipient_ready():
                        r.arm_pick(self.tool, *pos)
            elif hasattr(r, "pick_ok") and not r.pick_ok():  # Greifer leer oder Werkzeug liegt noch da
                r.arm_release()  # aufmachen, Arm aus dem Bild; danach neu erkennen und nochmal greifen
                if self.tries >= PICK_TRIES:
                    self._say("failed")
                    self._to("IDLE")
                else:
                    self._say("retry")
            else:
                r.table("handover")
                self._to("HANDOVER")

        elif self.state in ("FOLLOW", "FIND_PERSON", "DRIVE"):
            self._navigate(dt)

        elif self.state == "HANDOVER" and not r.busy():
            if r.arm == "holding":
                with self._control_lock:
                    if self._recipient_ready():
                        r.arm_handover()
            elif self.offered is None:  # Arm ist an der Hand: erst jetzt "Hier, bitte"
                self._say("handover")
                self.offered = self.timer
            elif self.release_wanted and self.timer - self.offered >= RELEASE_DELAY:
                self.release_to_recipient = True
                self._to("RELEASE")  # "danke" kam (auch schon unterwegs): jetzt, wo man zugreifen konnte

        elif self.state == "RELEASE" and not r.busy():
            if r.arm != "home":
                with self._control_lock:
                    if self._stop_pending:
                        return
                    check = self.goal == "bring" and self.release_to_recipient
                    if check and not self._recipient_ready():
                        self._to("IDLE")
                    else:
                        r.arm_release(require_recipient=check)
            elif r.level != "low":
                r.table("low")
            else:
                self._to("IDLE")

    def _recipient_ready(self):
        if (self.goal != "bring" or self._stop_pending or self._active_revision != self._target_revision
                or self.robot.follow_ambiguous()):
            return False
        recipient = self.robot.follow_person()
        return recipient is not None and 0 < recipient[1] <= ARRIVE_AT and valid_scan(self.robot.scan())

    def _start_navigation(self, goal):
        with self._control_lock:
            self._drive(0, 0)
            target = self._follow_settings["target"]
            self.robot.set_follow_appearance(target, lock_target=goal != "follow")
            self._active_revision = self._target_revision
            self.goal = goal
        self.recentering = self.search_complete = False
        self.last_offset, self.search_direction = None, 1.0  # ohne erste Sichtung links suchen
        self.search_rate = self.search_swept = 0.0
        self.release_to_recipient = False
        self.come_point = None
        self._to("FOLLOW" if goal == "follow" else "FIND_PERSON")

    def _search(self, settings):
        r = self.robot
        remaining = math.radians(settings["search_angle"]) - self.search_swept
        if self.timer >= CAP_SEARCH_DELAY and remaining <= SEARCH_ANGLE_TOL:
            self.search_complete = True
        if self.goal != "follow" and (r.follow_ambiguous() or self.search_complete or self.timer >= SEARCH_TIMEOUT):
            self._to("IDLE")
            self._say("lost")
        elif self.search_complete or self.timer < CAP_SEARCH_DELAY or not r.follow_search_ready():
            self._drive(0, 0)
        else:
            rate = min(CAP_SEARCH_W * settings["speed"] / FOLLOW_SPEED, remaining / SEARCH_COMMAND_HORIZON)
            self._follow_turn(math.copysign(rate, self.search_direction), r.scan())
            self.search_rate = self.cmd[1]

    def _navigate(self, dt):
        r = self.robot
        if r.arm != "home" or r.busy():
            self._to("IDLE")
            return
        settings = self.follow_settings
        speed = settings["speed"]
        turn_scale = speed / FOLLOW_SPEED
        p = r.follow_person()
        if p is None:
            self._search(settings)
            return

        bearing, dist = p
        offset = r.follow_image_offset()
        if offset is None or not -1 <= offset <= 1 or not math.isfinite(bearing) or not 0 < dist < math.inf:
            self._search(settings)
            return
        scan = r.scan()
        if not valid_scan(scan):
            self._drive(0, 0)
            return
        if self.state == "FIND_PERSON":
            self._to("DRIVE")
        self.timer = self.search_swept = 0.0
        self.search_complete = False
        self._remember_follow_side(offset)
        if self.goal == "follow":
            standoff, tolerance = settings["stop_distance"], settings["distance_tolerance"]
            if dist <= standoff + tolerance:
                self.recentering = False
                if dist < standoff - tolerance:
                    self._back_away(standoff - dist, speed)
                else:
                    self._drive(0, 0)
                return
            threshold = CAP_RECENTERED if self.recentering else CAP_EDGE
            self.recentering = abs(offset) >= threshold
            if self.recentering:
                self._follow_turn(CAP_EDGE_W * turn_scale * offset, scan)
                return
            approach_speed = speed * min(1.0, (dist - standoff) / FOLLOW_BRAKE_RANGE)
        else:
            if self.goal == "come":
                x, y, yaw = r.pose()
                if self.come_point is None:
                    self.come_point = x + dist * math.cos(yaw + bearing), y + dist * math.sin(yaw + bearing)
                dx, dy = self.come_point[0] - x, self.come_point[1] - y
                bearing, dist = math.remainder(math.atan2(dy, dx) - yaw, 2 * math.pi), math.hypot(dx, dy)
            if dist <= ARRIVE_AT:
                self._drive(0, 0)
                if self.goal == "come":
                    self._to("IDLE")
                    self._say("here")
                else:
                    self._to("PICK")
                return
            if self._stuck(dist, dt):
                return
            approach_speed = speed
        if hasattr(r, "route"):
            bearing = r.route(bearing, dist)
        centered = self.goal == "follow" and abs(offset) <= CAP_CENTER
        v, w = self._steer(bearing, dist, scan, prefer_straight=centered)
        v = min(v, approach_speed)
        w = max(-FOLLOW_W_MAX, min(FOLLOW_W_MAX, w * turn_scale))
        if v == 0:
            self._follow_turn(w, scan)
        else:
            self._drive(v, w)

    def _back_away(self, deficit, speed):
        scan = self.robot.measured_scan()
        if len(scan) != BINS:
            self._drive(0, 0)
            return
        room = deficit
        for i, sector in REAR_SECTORS:
            angle, distance = scan[i]
            if not (abs(angle - sector) <= LIDAR_HALF_BIN + 1e-9 and 0 < distance < math.inf):
                room = 0  # keine verlässliche Sicht in diesen Teil des Rückraums
                break
            # Die kürzeste Messung kann irgendwo im 5°-Sektor liegen.
            off_axis = math.pi - abs(angle)  # 0 = gerade nach hinten
            lateral = distance * math.sin(max(0, off_axis - LIDAR_HALF_BIN))
            if lateral <= HALF_WIDTH:
                behind = distance * math.cos(min(math.pi / 2, off_axis + LIDAR_HALF_BIN))
                room = min(room, behind - REAR_STOP)
                if room <= REAR_STOP_MARGIN:
                    room = 0  # Auch vor einem Hindernis vollständig zum Stillstand kommen.
                    break
        self._drive(-0.5 * speed * max(0.0, min(1.0, room / FOLLOW_BRAKE_RANGE)), 0)

    def _stuck(self, dist, dt):
        if dist < self.best - PROGRESS:
            self.best, self.stuck = dist, 0.0
        else:
            self.stuck += dt
        if self.stuck <= STUCK_AFTER:
            return False
        self._drive(0, 0)
        if self.goal == "come":
            self._to("IDLE")
            self._say("blocked")
        elif not self.waiting:
            self.waiting = True
            self._say("stuck")
        elif self.stuck > STUCK_AFTER + WAIT_FOR_PERSON:
            self._to("IDLE")
            self._say("giveup")
        return True

    def _follow_turn(self, w, scan):
        clear = valid_scan(scan) and all(d > CAP_TURN_CLEARANCE for _, d in scan)
        self._drive(0, max(-FOLLOW_W_MAX, min(FOLLOW_W_MAX, w)) if clear else 0)

    def _remember_follow_side(self, offset):
        direction = offset  # links im Kamerabild ist positiv, unabhängig von der LiDAR-Kalibrierung
        if abs(offset) < CAP_CENTER and self.last_offset is not None:
            direction = offset - self.last_offset
            if abs(direction) < CAP_MOTION_MIN:
                return
        self.last_offset = offset
        if direction:
            self.search_direction = direction

    def _steer(self, bearing, dist, scan, *, prefer_straight=False):
        # Lokal reaktiv (freier Korridor Richtung bearing); den groben Weg plant robot.route() auf der Karte
        need = min(dist - 0.3, SLOW_FROM)

        # Jenseits dieser konservativen Grenze kann ein Echo nicht im Bremskorridor liegen.
        nearby = [(a, d) for a, d in scan if d <= SLOW_FROM + HALF_WIDTH]

        def clearance(angle, stop_below):
            nearest = SLOW_FROM
            for a, d in nearby:
                delta = a - angle
                cosine = math.cos(delta)
                forward = d * cosine
                if cosine > 0 and forward < nearest and abs(d * math.sin(delta)) < HALF_WIDTH:
                    nearest = forward
                    if nearest < stop_below:  # Für diese Entscheidung genügt schon das erste Hindernis.
                        break
            return nearest

        ahead = clearance(0.0, STOP_AT)
        if prefer_straight and abs(bearing) <= 2 * LIDAR_HALF_BIN and ahead >= need:
            target = 0.0  # Zwischen den realen LiDAR-Sektormitten bei ±2,5° liegt die Geradeausfahrt.
        else:
            # Bei gleichem Winkelfehler entscheidet die Scanreihenfolge.
            for target, echo_dist in sorted(scan, key=lambda ray: abs(ray[0] - bearing)):
                if echo_dist >= need and clearance(target, need) >= need:
                    break
            else:
                return 0.0, SEARCH_W
        v = V_MAX * max(0.0, min(1.0, (ahead - STOP_AT) / (SLOW_FROM - STOP_AT)))
        v *= max(0.0, math.cos(target))  # erst drehen, dann fahren
        return v, max(-1.5, min(1.5, 1.5 * target))

    def _drive(self, v, w):
        with self._control_lock:
            cancelled = self._stop_pending or (self.goal is not None and self._active_revision != self._target_revision)
            self.cmd = (0.0, 0.0) if cancelled else (v, w)
            self.robot.drive(*self.cmd)

    def _handle(self, cmd, arg):
        r = self.robot
        if cmd == "stop":
            with self._control_lock:
                self._drive(0, 0)
                self._to("IDLE")
                self._stop_pending = False
        elif cmd in ("come", "bring", "follow") and r.arm == "home" and not r.busy():
            if cmd == "bring":
                self.tool, self.drops = arg, 0
            self._start_navigation(cmd)
        elif cmd == "table":
            r.table(arg)
        elif cmd == "release" and self.state == "HANDOVER":
            self.release_wanted = True
        elif cmd == "release" and (r.arm == "handover" or (self.state == "IDLE" and r.arm == "holding")):
            self._drive(0, 0)
            self._to("RELEASE")

    def _to(self, state):
        if state == "IDLE" and self.goal is not None:
            self._drive(0, 0)
            self.robot.set_follow_appearance(None)
            self.goal = None
        self.state, self.timer = state, 0.0
        if state == "DRIVE":
            self.best, self.stuck, self.waiting = math.inf, 0.0, False
        if state == "PICK":
            self.tries = 0
        if state == "HANDOVER":
            self.offered, self.release_wanted = None, False


if __name__ == "__main__":
    # Selbsttest ohne Fenster: Werkzeug holen, um ein Hindernis herum, übergeben.
    from robot import FakeRobot

    t = [0.0]
    said = []
    robot = FakeRobot(clock=lambda: t[0])
    brain = Brain(robot, say=said.append)

    def run(seconds, until=None):
        for _ in range(int(seconds / 0.05)):
            t[0] += 0.05
            brain.tick(0.05)
            robot.step(0.05)
            if until and until():
                return

    assert "nicht auf dem Tisch" in brain.bring("hammer")
    brain.bring("pliers")
    run(1)
    assert brain.state in ("FIND_PERSON", "DRIVE") and robot.arm == "home", "erst fahren, nicht vorher greifen"
    run(90, until=lambda: brain.state == "PICK")
    assert math.hypot(robot.x - robot.person_pos[0], robot.y - robot.person_pos[1]) < 1.0, "greift erst bei der Person"
    run(90, until=lambda: brain.state == "HANDOVER" and robot.arm == "handover")
    assert brain.state == "HANDOVER", brain.state
    assert robot.holding == "pliers" and "pliers" not in robot.tools()
    assert math.hypot(robot.x - robot.person_pos[0], robot.y - robot.person_pos[1]) < 1.0
    assert not said, "\"Hier, bitte\" erst, wenn der Arm an der Hand ist"
    brain.release()  # "danke" schon unterwegs: erst ankommen, dann kurz zugreifen lassen, dann los
    run(1.0)
    assert brain.state == "HANDOVER" and robot.holding == "pliers", "nicht schon unterwegs loslassen"
    run(10, until=lambda: brain.state == "IDLE")
    assert any(s in LINES["handover"] for s in said), said
    assert brain.state == "IDLE" and robot.holding is None and robot.level == "low"

    # Übergabe unterbrochen (Hintergrund-"komm her" vor dem Fix): "lass los" muss trotzdem loslassen
    assert "nichts loszulassen" in brain.release()
    robot.arm, robot.holding, brain.state = "handover", "pliers", "DRIVE"
    assert "schon hin" in brain.come() and brain.q.empty(), "mit ausgestrecktem Arm nicht losfahren"
    assert brain.release() == "Lasse los."
    run(10, until=lambda: brain.state == "IDLE")
    assert robot.holding is None and robot.arm == "home", (robot.holding, robot.arm)

    # Werkzeug fällt beim Tragen raus -> neu greifen; an der Hand leer -> die Person hat es -> fertig
    robot.person_pos = [robot.x + 0.6, robot.y]
    said.clear()
    brain.bring("pliers") if "pliers" in robot.tools() else brain.bring(next(iter(robot.tools())))
    run(30, until=lambda: brain.state == "HANDOVER")
    tool = robot.holding
    robot.on_table[tool] = (0.2, 0.0)  # liegt wieder auf dem Tisch
    robot.dropped = True
    run(0.1)
    assert brain.state == "PICK" and said[-1] in LINES["dropped"], (brain.state, said)
    run(30, until=lambda: brain.state == "HANDOVER" and brain.offered is not None)
    robot.dropped = True
    run(0.1)
    run(10, until=lambda: brain.state == "IDLE")
    assert brain.state == "IDLE" and robot.holding is None, brain.state
    del robot.dropped

    # Gerade außerhalb des Bilds auf der Suchseite. Die Suchfahrt ist auf maximal 180° begrenzt.
    direction = robot.th + math.radians(55)
    robot.person_pos = [robot.x + 1.8 * math.cos(direction), robot.y + 1.8 * math.sin(direction)]
    brain.come()
    run(60, until=lambda: brain.state == "IDLE")
    assert said[-1] in LINES["here"], said
    assert not getattr(robot, "collisions", 0), robot.collisions

    # Fahrbasis tot: nicht ewig "fahren", sondern Person herbitten, dann trotzdem übergeben
    robot.drive = lambda v, w: None
    robot.person_pos = [robot.x + 3.0, robot.y]
    robot.th = 0.0
    said.clear()
    brain.bring("wrench")
    run(15)
    assert brain.state == "DRIVE" and any(s in LINES["stuck"] for s in said), (brain.state, said)
    robot.person_pos = [robot.x + 0.6, robot.y]  # Person kommt her
    run(30, until=lambda: brain.state == "HANDOVER" and robot.arm == "handover")
    assert brain.state == "HANDOVER" and robot.holding == "wrench", brain.state
    brain.release()
    run(10, until=lambda: brain.state == "IDLE")
    brain.come()
    robot.person_pos = [robot.x + 3.0, robot.y]
    run(15, until=lambda: brain.state == "IDLE")
    assert brain.state == "IDLE" and said[-1] in LINES["blocked"], said
    del robot.drive

    # Greifen prüfen: erst zweimal daneben, dann klappt's; ganz daneben -> aufgeben
    misses = [False, False]

    def pick_ok():  # daneben gegriffen: das Werkzeug liegt in Wahrheit noch auf dem Tisch
        ok = misses.pop() if misses else True
        if not ok:
            robot.on_table[robot.holding] = (0.2, 0.0)
        return ok
    robot.pick_ok = pick_ok
    robot.person_pos = [robot.x + 0.6, robot.y]
    said.clear()
    brain.bring("ratchet")
    run(60, until=lambda: brain.state == "HANDOVER" and robot.arm == "handover")
    assert brain.state == "HANDOVER" and robot.holding == "ratchet", (brain.state, said)
    assert sum(s in LINES["retry"] for s in said) == 2, said
    brain.release()
    run(10, until=lambda: brain.state == "IDLE")
    misses[:] = [False] * 10
    robot.on_table["screwdriver"] = (0.2, 0.0)
    said.clear()
    brain.bring("screwdriver")
    run(60, until=lambda: brain.state == "IDLE")
    assert brain.state == "IDLE" and said[-1] in LINES["failed"] and robot.arm == "home", said
    del robot.pick_ok
    run(3, until=lambda: not robot.busy())  # nach dem letzten Fehlgriff den Arm fertig parken lassen
    # Werkzeug liegt quer: nicht greifen, Bescheid sagen
    robot.grasp_problem = lambda name: "skew"
    robot.on_table["wrench"] = (0.2, 0.0)
    said.clear()
    brain.bring("wrench")
    run(30, until=lambda: brain.state == "IDLE")
    assert said and said[-1] in [l.format(t=NAMES["wrench"]) for l in LINES["skew"]] and robot.arm == "home", said
    del robot.grasp_problem

    robot.person_pos = [1.0, 5.0]
    brain.come()
    run(3)
    assert brain.state in ("FIND_PERSON", "DRIVE"), brain.state
    brain.stop()
    run(0.1)
    assert brain.state == "IDLE" and robot.v == 0

    # Beide Kopfmerkmale: fremde Person ignorieren, Abstand halten, beim Weitergehen wieder folgen.
    robot = FakeRobot(clock=lambda: t[0])
    brain = Brain(robot, say=said.append)
    robot.person_pos = [3.0, 1.0]
    for wanted, other in (("red_hair", "white_cap"), ("white_cap", "red_hair")):
        robot.person_appearance = other
        brain.follow(wanted)
        run(0.1)
        assert robot.person() and brain.state == "FOLLOW" and brain.cmd == (0, 0)
        robot.person_appearance = wanted
        run(0.1)
        assert 0 < robot.v <= brain.follow_settings["speed"]
        run(30)
        assert brain.state == "FOLLOW" and brain.cmd == (0, 0)
        assert abs(robot.person()[1] - brain.follow_settings["stop_distance"]) <= brain.follow_settings["distance_tolerance"]
        robot.person_pos[0] += 1
        run(0.1)
        assert robot.v > 0
        robot.person_appearance = other
        run(0.05)
        assert brain.cmd == (0, 0)

    # Sichtung vorhanden, aber LiDAR veraltet oder der Weg direkt vor der Basis verstellt.
    robot.person_appearance = "white_cap"
    robot.scan = lambda: [(0.0, 0.0)]
    run(0.1)
    assert brain.cmd == (0, 0)
    del robot.scan
    robot.obstacles = [(robot.x + 0.4, robot.y, 0.12)]
    run(0.05)
    assert robot.v == 0
    brain.stop()
    run(0.05)
    assert brain.state == "IDLE" and brain.cmd == (0, 0) and robot.follow_person() is None

    brain.set_follow_settings(search_angle=15)
    brain.follow("red_hair")
    run(SEARCH_TIMEOUT + 0.1)
    assert brain.state == "FOLLOW" and brain.cmd == (0, 0)
    brain.follow("white_cap")
    run(0.05)
    brain.come()
    run(0.05)
    assert brain.state == "DRIVE" and robot.follow_person() is not None
    robot.person_pos = [robot.x - 1, robot.y]  # gleich nach der ersten Sichtung aus dem Bild
    run(0.05)
    assert robot.person() is None and brain.cmd == (0, 0)
    robot.arm = "handover"
    assert "Ruhepose" in brain.follow("white_cap") and brain.q.empty()

    # Stopp/Zielwechsel während das Tischbild rechnet: selbst im selben Takt darf kein Armauftrag mehr starten.
    for action in ("stop", "target"):
        robot = FakeRobot(clock=lambda: t[0])
        robot.person_pos = [robot.x + 0.6, robot.y]
        brain = Brain(robot, say=said.append)
        brain.bring("ratchet")
        brain.tick(0)
        assert brain.state == "PICK"
        robot.level = "grab"
        def interrupted_tools(max_age=0):
            if action == "stop":
                brain.stop()
            else:
                brain.set_follow_settings(target="red_hair")
            return dict(robot.on_table)
        robot.tools = interrupted_tools
        brain.tick(0.05)
        brain.tick(0.05)
        assert brain.state == "IDLE" and robot.holding is None and "ratchet" in robot.on_table

    robot = FakeRobot(clock=lambda: t[0])
    robot.person_pos = [robot.x + 0.6, robot.y]
    brain = Brain(robot, say=said.append)
    brain.bring("ratchet")
    run(15, until=lambda: robot.holding is not None)
    robot.person_pos = [robot.x - 2, robot.y]
    run(3)
    assert brain.state == "IDLE" and robot.arm == "holding" and robot.holding == "ratchet"
    assert brain.release() == "Lasse los."
    run(6, until=lambda: brain.state == "IDLE")
    assert robot.arm == "home" and robot.holding is None

    # Frühes Danke, dann fällt die letzte Bestätigung genau vor dem Öffnen weg.
    for loss in ("person", "ambiguous", "lidar", "taken"):
        robot = FakeRobot(clock=lambda: t[0])
        robot.person_pos = [robot.x + 0.6, robot.y]
        brain = Brain(robot, say=said.append)
        brain.bring("ratchet")
        run(15, until=lambda: brain.state == "HANDOVER")
        brain.release()
        run(10, until=lambda: brain.state == "RELEASE")
        assert brain.state == "RELEASE" and robot.holding == "ratchet"
        if loss == "ambiguous":
            robot.follow_ambiguous = lambda: True
        elif loss == "lidar":
            robot.scan = lambda: [(0.0, 0.0)]
        else:
            robot.person_pos = [robot.x - 2, robot.y]
        if loss == "taken":
            robot.dropped = True  # Rückmeldung: Greifer ist tatsächlich bereits leer
        run(6, until=lambda: brain.state == "IDLE")
        if loss != "taken":
            assert robot.holding == "ratchet" and robot.arm == "handover"
            brain.release()  # ausdrücklich nach dem Abbruch, auch ohne automatische Zielfreigabe
            run(6, until=lambda: brain.state == "IDLE")
        assert robot.arm == "home" and robot.holding is None
    print("ok", said)
