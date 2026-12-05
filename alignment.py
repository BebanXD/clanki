"""Draufsicht auf einen Ausrichtstoß. Arm-x zeigt vorwärts, Arm-y nach links (m, rad)."""
import math
from dataclasses import dataclass


DEFAULT_TOLERANCE_DEG = 12.0  # Kalibrierknopf: erlaubte Abweichung von der Radialen
MAX_SWEEP = math.radians(24)  # Kalibrierknopf: Winkel je Stoß vor der nächsten Aufnahme


@dataclass(frozen=True)
class ToolPose:
    x: float
    y: float
    angle: float  # ungerichtete Längsachse ab Arm-x
    length: float
    width: float
    grasp_xy: tuple[float, float] | None = None  # angelernter Greifpunkt; im Kapselmodell die Mitte


def axis_error(pose):
    """Kleinster signierter Achsfehler; beide Enden dürfen zur Arm-Basis zeigen."""
    return math.remainder(pose.angle - math.atan2(pose.y, pose.x), math.pi)


@dataclass(frozen=True)
class Nudge:
    """Kapselmodell: die rechte Backe stützt das runde Ende, die linke schwenkt ein."""
    pose: ToolPose
    anchor: tuple[float, float]  # Mittelpunkt der abgestützten Rundung, ohne Schlupf
    bearing: float               # Radiale durch den Stützpunkt, quer dazu schließen die Backen
    radius: float                # Abstand zwischen den Mittelpunkten der beiden Rundungen
    start_angle: float
    sweep: float

    @property
    def pivot(self):
        """Kontaktpunkt der feststehenden rechten Backe."""
        x, y = self.anchor
        half = self.pose.width / 2
        return x + half * math.sin(self.bearing), y - half * math.cos(self.bearing)

    def _axis(self, fraction):
        angle = self.start_angle + fraction * self.sweep
        return angle, self.radius * math.cos(angle), self.radius * math.sin(angle)

    def contact(self, fraction):
        """Kontakt der linken Backe auf dem Schließbogen, von 0 bis 1."""
        _, dx, dy = self._axis(fraction)
        half = self.pose.width / 2
        return (self.anchor[0] + dx - half * math.sin(self.bearing),
                self.anchor[1] + dy + half * math.cos(self.bearing))

    def pose_at(self, fraction):
        """Erwartete Lage im Modell; am Roboter wird nach dem Stoß neu gemessen."""
        angle, dx, dy = self._axis(fraction)
        return ToolPose(self.anchor[0] + dx / 2, self.anchor[1] + dy / 2,
                        angle % math.pi, self.pose.length, self.pose.width)

    def progress_deg(self, observed):
        """Tatsächliche Drehung in Stoßrichtung, auch beim Überqueren der Querstellung."""
        rotation = math.remainder(observed.angle - self.pose.angle, math.pi)
        return math.degrees(rotation) * math.copysign(1, self.sweep)


def plan_nudge(pose, tolerance_deg=DEFAULT_TOLERANCE_DEG):
    """Innerhalb der Toleranz direkt greifen, sonst einen einzelnen Schließbogen planen."""
    error = axis_error(pose)
    if abs(error) <= math.radians(tolerance_deg) + 1e-12:
        return None

    # Die bewegliche Backe beginnt immer am weiter links liegenden Ende.
    radial = math.atan2(pose.y, pose.x)
    start = radial + error + (math.pi if error < 0 else 0)
    radius = pose.length - pose.width
    anchor = (pose.x - radius / 2 * math.cos(start), pose.y - radius / 2 * math.sin(start))
    bearing = math.atan2(anchor[1], anchor[0])
    # Nähere der beiden radialen Endlagen. So nimmt der seitliche Backenabstand
    # bei beiden Schräglagen monoton ab, auch wenn das Werkzeug exakt quer liegt.
    correction = math.remainder(bearing - start, math.pi)
    sweep = max(-MAX_SWEEP, min(MAX_SWEEP, correction))
    return Nudge(pose, anchor, bearing, radius, start, sweep)
