"""Ablaufsteuerung: IDLE → FIND_PERSON → DRIVE → PICK → HANDOVER → IDLE.

Erst zur Person fahren, erst dort greifen und reichen: unterwegs hält der Arm nichts, und
gegeben wird nur, wenn die Person wirklich da ist.

`tick(dt)` läuft in der Hauptschleife. Befehle kommen aus anderen Threads
(Voice) über die Methoden unten; die werfen nur in eine Queue.
"""
import math
import queue

from robot import TABLE_LEVELS

V_MAX = 0.8        # m/s im Freien
SLOW_FROM = 1.5    # ab hier bremsen (m, LiDAR vorn)
STOP_AT = 0.4      # harte Stoppzone (m)
ARRIVE_AT = 0.75   # Abstand zur Person bei Ankunft (m)
SEARCH_W = 0.6     # Drehgeschwindigkeit beim Suchen (rad/s)
SEARCH_TIMEOUT = 15.0
LOST_TIMEOUT = 4.0
HALF_WIDTH = 0.4  # halbe Roboterbreite + Sicherheitsabstand (m)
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
        self.goal = None  # "bring" | "come"
        self.timer = 0.0
        self.cmd = (0.0, 0.0)
        self.last = None

    # --- Befehle (thread-sicher) ---
    def bring(self, tool):
        seen = self.robot.tools()
        if tool not in seen:
            return f"{tool} liegt nicht auf dem Tisch. Ich sehe: {', '.join(seen) or 'nichts'}."
        self.q.put(("bring", tool))
        return f"Okay, ich hole {tool}."

    def come(self):
        self.q.put(("come", None))
        return "Ich komme."

    def set_table(self, level):
        if level not in TABLE_LEVELS:
            return f"Unbekannte Höhe. Möglich: {', '.join(TABLE_LEVELS)}."
        self.q.put(("table", level))
        return "Okay."

    def release(self):
        self.q.put(("release", None))
        return "Okay."

    def stop(self):
        self._drive(0, 0)  # sofort, nicht erst im nächsten tick
        self.q.put(("stop", None))
        return "Gestoppt."

    def describe(self):
        tools = ", ".join(self.robot.tools()) or "keine Werkzeuge"
        p = self.robot.person()
        person = f"eine Person in {p[1]:.1f} m" if p else "keine Person"
        return f"Auf dem Tisch: {tools}. Vorne: {person}. Zustand: {self.state}."

    # --- Hauptschleife ---
    def tick(self, dt):
        while not self.q.empty():
            self._handle(*self.q.get())
        r = self.robot
        self.timer += dt

        if self.state == "PICK" and not r.busy():
            if r.level != "grab":
                r.table("grab")
            elif r.arm != "holding":
                pos = r.tools().get(self.tool)
                if pos is None:  # in der Zwischenzeit weggenommen oder nicht mehr erkannt
                    self.say(f"{self.tool} liegt nicht mehr auf dem Tisch.")
                    self._to("IDLE")
                    return
                r.arm_pick(self.tool, *pos)
            else:
                r.table("handover")
                self._to("HANDOVER")

        elif self.state == "FIND_PERSON":
            if r.person():
                self._to("DRIVE")
            elif self.timer > SEARCH_TIMEOUT:
                self._drive(0, 0)
                self.say("Ich finde dich nicht. Wo bist du?")
                self._to("IDLE")
            else:
                self._drive(0, SEARCH_W)

        elif self.state == "DRIVE":
            p = r.person()
            if p:
                self.last, self.timer = p, 0.0
            else:
                # Person kurz aus dem Bild (z. B. beim Ausweichen): letzte Position mit eigener Bewegung fortschreiben
                v, w = self.cmd
                self.last = (self.last[0] - w * dt, self.last[1] - v * dt)
                if self.timer > LOST_TIMEOUT:
                    self._drive(0, 0)
                    self._to("FIND_PERSON")
                    return
            bearing, dist = self.last
            if dist < self.best - PROGRESS:
                self.best, self.stuck = dist, 0.0
            else:
                self.stuck += dt
            if hasattr(r, "route"):  # Karte vorhanden: um Hindernisse/Sackgassen herum planen statt direkt drauf zu
                bearing = r.route(bearing, dist)
            if dist <= ARRIVE_AT:
                self._drive(0, 0)
                if p is None:
                    self._to("FIND_PERSON")
                elif self.goal == "come":
                    self.say("Bin da.")
                    self._to("IDLE")
                else:
                    self._to("PICK")  # erst jetzt greifen, die Person steht ja da
                return
            if self.stuck > STUCK_AFTER:
                self._drive(0, 0)
                if self.goal == "come":
                    self.say("Ich komme nicht weiter zu dir durch.")
                    self._to("IDLE")
                elif not self.waiting:
                    self.waiting = True
                    self.say("Ich komm nicht näher ran. Komm bitte zu mir, dann geb ich's dir.")
                elif self.stuck > STUCK_AFTER + WAIT_FOR_PERSON:
                    self.say("Ich warte nicht länger. Sag Bescheid, wenn du es noch brauchst.")
                    self._to("IDLE")
                return  # stehen bleiben; kommt die Person nah genug, geht es oben mit PICK weiter
            self._drive(*self._steer(bearing, dist))

        elif self.state == "HANDOVER" and not r.busy() and r.arm == "holding":
            r.arm_handover()
            self.say("Hier, bitte.")

        elif self.state == "RELEASE" and not r.busy():
            if r.arm != "home":
                r.arm_release()
            elif r.level != "low":
                r.table("low")
            else:
                self._to("IDLE")

    def _steer(self, bearing, dist):
        # Lokal reaktiv (freier Korridor Richtung bearing); den groben Weg plant robot.route() auf der Karte
        scan = self.robot.scan()
        need = min(dist - 0.3, SLOW_FROM)

        def clearance(tgt):  # wie weit ist ein roboterbreiter Korridor in Richtung tgt frei?
            hits = [d * math.cos(a - tgt) for a, d in scan
                    if math.cos(a - tgt) > 0 and abs(d * math.sin(a - tgt)) < HALF_WIDTH]
            return min(hits, default=99.0)

        free = [a for a, _ in scan if clearance(a) >= need]
        if not free:
            return 0.0, SEARCH_W
        target = min(free, key=lambda a: abs(a - bearing))
        ahead = clearance(0.0)
        v = V_MAX * max(0.0, min(1.0, (ahead - STOP_AT) / (SLOW_FROM - STOP_AT)))
        v *= max(0.0, math.cos(target))  # erst drehen, dann fahren
        return v, max(-1.5, min(1.5, 1.5 * target))

    def _drive(self, v, w):
        self.cmd = (v, w)
        self.robot.drive(v, w)

    def _handle(self, cmd, arg):
        r = self.robot
        if cmd == "stop":
            self._drive(0, 0)
            self._to("IDLE")
        elif cmd == "bring":
            self.goal, self.tool = "bring", arg
            self._to("FIND_PERSON")
        elif cmd == "come":
            self.goal = "come"
            self._to("FIND_PERSON")
        elif cmd == "table":
            r.table(arg)
        elif cmd == "release" and self.state == "HANDOVER":
            self._to("RELEASE")

    def _to(self, state):
        self.state, self.timer = state, 0.0
        if state == "DRIVE":
            self.best, self.stuck, self.waiting = math.inf, 0.0, False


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
    assert "Hier, bitte." in said
    brain.release()
    run(10, until=lambda: brain.state == "IDLE")
    assert brain.state == "IDLE" and robot.holding is None and robot.level == "low"

    robot.person_pos = [7.5, 0.5]  # hinter dem Roboter
    brain.come()
    run(60, until=lambda: brain.state == "IDLE")
    assert said[-1] == "Bin da.", said
    assert not getattr(robot, "collisions", 0), robot.collisions

    # Fahrbasis tot: nicht ewig "fahren", sondern Person herbitten, dann trotzdem übergeben
    robot.drive = lambda v, w: None
    robot.person_pos = [robot.x + 3.0, robot.y]
    robot.th = 0.0
    said.clear()
    brain.bring("wrench")
    run(15)
    assert brain.state == "DRIVE" and any("Komm bitte zu mir" in s for s in said), (brain.state, said)
    robot.person_pos = [robot.x + 0.6, robot.y]  # Person kommt her
    run(30, until=lambda: brain.state == "HANDOVER" and robot.arm == "handover")
    assert brain.state == "HANDOVER" and robot.holding == "wrench", brain.state
    brain.release()
    run(10, until=lambda: brain.state == "IDLE")
    brain.come()
    robot.person_pos = [robot.x + 3.0, robot.y]
    run(15, until=lambda: brain.state == "IDLE")
    assert brain.state == "IDLE" and "nicht weiter" in said[-1], said
    del robot.drive

    robot.person_pos = [1.0, 5.0]
    brain.come()
    run(3)
    assert brain.state in ("FIND_PERSON", "DRIVE"), brain.state
    brain.stop()
    run(0.1)
    assert brain.state == "IDLE" and robot.v == 0
    print("ok", said)
