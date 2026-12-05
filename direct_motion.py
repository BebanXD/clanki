"""Begrenzte Fahr- und Drehaufträge auf Basis frischer LiDAR-Messungen."""
import math

from lidar import BINS, bin_angle


LINEAR_SPEED = 0.10  # m/s
TURN_SPEED = 0.50  # rad/s
HALF_WIDTH = 0.40  # m, einschließlich Sicherheitsabstand
FRONT_CLEARANCE = 0.40  # m, gemessen ab LiDAR
REAR_CLEARANCE = 0.60  # m, gemessen ab LiDAR
TURN_CLEARANCE = 0.60  # m in jeder Richtung
WATCHDOG_HORIZON = 0.60  # s, Basis-Watchdog mit Prüfintervall
HALF_BIN = math.pi / BINS
SCAN_ANGLES = tuple(bin_angle(index) for index in range(BINS))


class DirectCommands:
    """Zeitbegrenzte, LiDAR-überwachte Befehle für die Ablaufsteuerung."""

    def turn(self, direction, degrees=90):
        if direction not in ("left", "right"):
            return "Drehrichtung muss left oder right sein."
        return self._request_motion("turn_" + direction, degrees, 360)

    def move(self, direction, distance_m=0.25):
        if direction not in ("forward", "backward"):
            return "Fahrtrichtung muss forward oder backward sein."
        return self._request_motion("forward" if direction == "forward" else "reverse", distance_m, 1)

    def _request_motion(self, face, value, limit):
        generation = self._stop_generation
        try:
            amount = float(value)
        except (ValueError, TypeError, OverflowError):
            amount = math.nan
        turning = face.startswith("turn_")
        if isinstance(value, bool) or not 0 < amount <= limit:
            return ("Der Drehwinkel muss größer als 0 und höchstens 360 Grad sein." if turning else
                    "Die Strecke muss größer als 0 und höchstens 1 Meter sein.")
        with self._control_lock:
            if reason := self._motion_blocked(starting=True):
                return reason
            if not self.q.empty() and not self._stop_pending:
                return "Es wartet bereits ein Auftrag."
            distance = math.radians(amount) if turning else amount
            if not self._queue_if_current(generation, "motion", (face, distance)):
                return "Fahrbefehl durch Stopp verworfen."
        return "Drehung angefragt." if turning else "Fahrt angefragt."

    def _motion_blocked(self, *, starting):
        r = self.robot
        if not r.drive_available:
            return "Keine Fahrbasis angeschlossen."
        if r.busy() or r.arm != "home" or r.holding is not None:
            return "Ein Auftrag oder der Arm ist noch aktiv."
        if getattr(r, "manual_grip", False):
            return "Der Greifer ist belegt."
        if starting:
            base = getattr(r, "base", None)
            moving = base.moving if base is not None else r.v or r.w
            if self.state != "IDLE" or moving:
                return "Ein Auftrag oder die Fahrbasis ist noch aktiv."
        return None

    def _begin_motion(self, args):
        with self._control_lock:
            if self._stop_pending:
                return
            reason = self._motion_blocked(starting=True)
            if reason is None:
                self._motion_face, self._remaining = args
                speed = TURN_SPEED if self._motion_face.startswith("turn_") else LINEAR_SPEED
                self._motion_deadline = self._clock() + self._remaining / speed
                self._to("DIRECT")
        if reason is not None:
            self.say(reason)

    def _tick_motion(self, dt):
        if self._stop_pending:
            return
        if self._remaining <= 1e-8 or self._clock() >= self._motion_deadline:
            self._finish_motion("Bewegung beendet.")
            return
        if reason := self._motion_blocked(starting=False):
            self._finish_motion(f"Bewegung gestoppt. {reason}")
            return
        if dt <= 0:
            return
        turning = self._motion_face.startswith("turn_")
        reverse = self._motion_face == "reverse"
        sign = -1 if reverse or self._motion_face == "turn_right" else 1
        scan = self.robot.measured_scan()
        if self._stop_pending:
            return
        if not _motion_clear(scan, turning=turning, reverse=reverse):
            self._finish_motion("Bewegung gestoppt. Der Weg ist nicht frei.")
            return
        if self._clock() >= self._motion_deadline:
            self._finish_motion("Fahrzeit während der Abstandsprüfung abgelaufen.")
            return
        if reason := self._motion_blocked(starting=False):
            self._finish_motion(f"Bewegung gestoppt. {reason}")
            return
        # Ohne Rad-Odometrie sind Weg und Winkel eine zeitgesteuerte Schätzung.
        step = min(self._remaining, (TURN_SPEED if turning else LINEAR_SPEED) * dt)
        velocity = sign * step / dt
        self._drive(0 if turning else velocity, velocity if turning else 0, direct=True)
        self._remaining -= step

    def _finish_motion(self, message):
        with self._control_lock:
            if self._stop_pending:
                return
            self._drive(0, 0)
            self._to("IDLE")
        self.say(message)


def _motion_clear(scan, *, turning, reverse):
    if len(scan) != BINS:
        return False

    buffer = (REAR_CLEARANCE if reverse else FRONT_CLEARANCE) + LINEAR_SPEED * WATCHDOG_HORIZON
    for (angle, distance), center in zip(scan, SCAN_ANGLES):
        if not math.isclose(angle, center, rel_tol=0, abs_tol=HALF_BIN + 1e-9):
            return False
        axis = math.pi - abs(center) if reverse else abs(center)
        if not turning and axis > math.pi / 2 + HALF_BIN + 1e-9:
            continue
        if not 0 < distance < math.inf:
            return False
        if turning:
            if distance <= TURN_CLEARANCE:
                return False
        else:
            # Das Echo kann an jeder Stelle innerhalb des 5°-Sektors liegen.
            lateral = distance * math.sin(max(0, axis - HALF_BIN))
            ahead = distance * math.cos(min(math.pi / 2, axis + HALF_BIN))
            if lateral <= HALF_WIDTH and ahead <= buffer:
                return False
    return True
