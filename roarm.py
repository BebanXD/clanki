"""Waveshare RoArm-M2 über USB-Seriell (JSON-Zeilen, 115200 Baud).

Befehle laut Firmware (github.com/waveshareteam/roarm_m2, RoArm-M2_example/json_cmd.h):
  {"T":100}                                   Grundstellung
  {"T":104,"x":..,"y":..,"z":..,"t":..,"spd":..}  Greifer zu x/y/z (mm, Arm-Basis), t = Greiferwinkel (rad)
  {"T":105}  -> {"T":1051,"x":..,"y":..,"z":..,"t":..,...}   aktuelle Position
  {"T":106,"cmd":1.57|3.14}                   Greifer auf / zu
  {"T":210,"cmd":0|1}                         Motoren locker / fest

  uv run roarm.py            Port suchen, Position anzeigen
  uv run roarm.py home       Grundstellung
  uv run roarm.py test       Selbsttest ohne Arm
"""
import glob
import json
import os
import sys
import time

# Kalibrierknöpfe: an der echten Montage nachmessen
Z_ABOVE = 120.0    # mm über der Arm-Basis: Anfahrhöhe über dem Werkzeug (nach der Einmessung: Tisch + ABOVE_TABLE)
Z_GRAB = 20.0      # mm: Greifhöhe (nach der Einmessung: Tisch + GRAB_TABLE)
GRAB_TABLE = 12.0  # mm über der eingemessenen Tischfläche greifen (halbe Werkzeugdicke)
ABOVE_TABLE = 100.0  # mm über der Tischfläche anfahren


def set_table_height(z_table_mm):
    """Tischhöhe aus der Einmessung (real_robot: Arm einmessen) übernehmen."""
    global Z_GRAB, Z_ABOVE
    Z_GRAB, Z_ABOVE = z_table_mm + GRAB_TABLE, z_table_mm + ABOVE_TABLE
GRIP_OPEN, GRIP_CLOSED = 1.57, 3.14   # rad, aus json_cmd.h ("release"/"grab")
HANDOVER = (200.0, 0.0, 250.0)        # mm: Übergabepose, Greifer vorn oben
SPEED = 0.25                          # wie im Firmware-Beispiel
REACHED_MM = 8.0   # so nah = angekommen
MOVE_TIMEOUT = 6.0  # s
SETTLE = 0.3       # s unten zur Ruhe kommen, bevor der Greifer schließt
GRIP_WAIT = 1.5    # s nach dem Zugreifen, bevor es hochgeht (Greifer schließt langsamer als gedacht)


def find_port(exclude=()):
    """Den Port, an dem ein RoArm auf {"T":105} mit T=1051 antwortet (der LiDAR hängt ggf. auch an USB-Seriell)."""
    ports = [p for p in glob.glob("/dev/serial/by-id/*") + glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*")
             if os.path.realpath(p) not in {os.path.realpath(e) for e in exclude}]
    for port in dict.fromkeys(os.path.realpath(p) for p in ports):
        try:
            arm = RoArm(port)
            if arm.position():
                return arm
            arm.close()
        except Exception:
            pass
    return None


class RoArm:
    def __init__(self, port, serial_cls=None):
        if serial_cls is None:
            import serial
            serial_cls = serial.Serial
        # RTS/DTR nicht schalten: sonst startet der ESP32 im Arm beim Öffnen neu (so auch die Waveshare-Beispiele)
        self.s = serial_cls(port, baudrate=115200, timeout=0.5, dsrdtr=None)
        self.s.setRTS(False)
        self.s.setDTR(False)
        self.t = GRIP_OPEN

    def send(self, **cmd):
        self.s.write((json.dumps(cmd) + "\n").encode())

    def position(self):
        """-> (x, y, z) in mm oder None. Die Firmware schickt auch Echos; nur T=1051 zählt."""
        self.s.reset_input_buffer()
        self.send(T=105)
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            line = self.s.readline().decode(errors="ignore").strip()
            if line.startswith("{"):
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if msg.get("T") == 1051:
                    return msg["x"], msg["y"], msg["z"]
        return None

    def move(self, x, y, z, wait=True):
        self.send(T=104, x=round(x, 1), y=round(y, 1), z=round(z, 1), t=self.t, spd=SPEED)
        if not wait:
            return True
        end = time.monotonic() + MOVE_TIMEOUT
        while time.monotonic() < end:
            p = self.position()
            if p and max(abs(a - b) for a, b in zip(p, (x, y, z))) <= REACHED_MM:
                return True
            time.sleep(0.1)
        return False  # nicht erreichbar oder blockiert; der Aufrufer entscheidet

    def torque(self, on):
        """Motoren fest (True) oder locker (False): locker lässt sich der Arm von Hand führen."""
        self.send(T=210, cmd=1 if on else 0)

    def grip(self, closed):
        self.t = GRIP_CLOSED if closed else GRIP_OPEN
        self.send(T=106, cmd=self.t, spd=0, acc=0)
        time.sleep(GRIP_WAIT if closed else 0.6)

    def home(self):
        self.send(T=100)
        time.sleep(2.0)

    def pick(self, x_mm, y_mm):
        """Werkzeug bei (x, y) greifen: Greifer auf, drüber, runter, zu, wieder hoch."""
        self.grip(False)
        self.move(x_mm, y_mm, Z_ABOVE)
        self.move(x_mm, y_mm, Z_GRAB)
        time.sleep(SETTLE)
        self.grip(True)
        self.move(x_mm, y_mm, Z_ABOVE)

    def place(self, x_mm, y_mm):
        """Gegriffenes Werkzeug bei (x, y) ablegen: drüber, runter, auf, hoch."""
        self.move(x_mm, y_mm, Z_ABOVE)
        self.move(x_mm, y_mm, Z_GRAB)
        self.grip(False)
        self.move(x_mm, y_mm, Z_ABOVE)

    def handover(self):
        self.move(*HANDOVER)

    def release(self):
        self.grip(False)
        self.home()

    def close(self):
        self.s.close()


class FakeSerial:
    """Für den Selbsttest: merkt sich Gesendetes, antwortet auf T=105 mit der zuletzt befohlenen Position."""
    def __init__(self, *a, **k):
        self.sent, self.pos, self.buf = [], (235.0, 0.0, 234.0), b""

    def setRTS(self, v):
        self.rts = v

    def setDTR(self, v):
        self.dtr = v

    def write(self, data):
        cmd = json.loads(data)
        self.sent.append(cmd)
        if cmd["T"] == 104:
            self.pos = (cmd["x"], cmd["y"], cmd["z"])
        if cmd["T"] == 105:
            x, y, z = self.pos
            self.buf += data + json.dumps({"T": 1051, "x": x, "y": y, "z": z, "t": 3.14}).encode() + b"\n"

    def readline(self):
        line, _, self.buf = self.buf.partition(b"\n")
        return line + b"\n" if line else b""

    def reset_input_buffer(self):
        self.buf = b""

    def close(self):
        pass


def selftest():
    global MOVE_TIMEOUT, SETTLE, GRIP_WAIT
    MOVE_TIMEOUT, SETTLE, GRIP_WAIT = 0.5, 0, 0
    arm = RoArm("fake", serial_cls=FakeSerial)
    assert arm.s.rts is False and arm.s.dtr is False
    assert arm.position() == (235.0, 0.0, 234.0)  # Echo der Anfrage wird übersprungen
    arm.pick(250, -40)
    moves = [(c["x"], c["y"], c["z"], c["t"]) for c in arm.s.sent if c["T"] == 104]
    grips = [c["cmd"] for c in arm.s.sent if c["T"] == 106]
    assert moves == [(250, -40, Z_ABOVE, GRIP_OPEN), (250, -40, Z_GRAB, GRIP_OPEN),
                     (250, -40, Z_ABOVE, GRIP_CLOSED)], moves
    assert grips == [GRIP_OPEN, GRIP_CLOSED]
    arm.release()
    assert arm.s.sent[-1] == {"T": 100} and arm.s.sent[-2]["cmd"] == GRIP_OPEN
    print("ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        selftest()
        sys.exit()
    arm = find_port()
    if not arm:
        sys.exit("Kein RoArm gefunden (USB eingesteckt? Arm eingeschaltet?)")
    print("RoArm an", arm.s.port, "Position (mm):", arm.position())
    if sys.argv[1:] == ["home"]:
        arm.home()
        print("Grundstellung:", arm.position())
