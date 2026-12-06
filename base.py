"""Fahrbasis: zwei Feetech-STS3215-Bus-Servos als Antriebsräder (Differentialantrieb, vorne zwei Lenkrollen),
am Waveshare-Bus-Servo-Adapter (CH343, 1 Mbaud). IDs 11 = links, 12 = rechts, spiegelbildlich eingebaut.

  uv run base.py test     Selbsttest ohne Hardware
  uv run base.py          Servos im Radmodus melden (fährt nicht)
"""
import glob
import math
import sys
import threading
import time

LEFT, RIGHT = 11, 12
# Vorwärts dreht links rückwärts, rechts vorwärts (getestet 05.12.: +800/-800 fuhr rückwärts, drive(0.1, 0) vorwärts)
SIGN = {LEFT: -1, RIGHT: +1}
# Kalibrierknöpfe: an der echten Basis nachmessen
WHEEL_D = 0.073       # m Raddurchmesser (Konrad 05.12.)
TRACK = 0.40          # m Abstand der Antriebsräder (Mitte zu Mitte), gemessen 05.12.
STEPS_REV = 4096      # Servo-Schritte je Umdrehung
MAX_STEPS = 2400      # Schritte/s, höchste Raddrehzahl
ACC = 50              # Servo-Beschleunigung (0 = sofort)
WATCHDOG = 0.5        # s ohne Fahrbefehl -> anhalten (Prozess hängt, Absturz)
TEMPERATURE_REGISTER = 63  # Feetech SMS/STS: aktuelle Temperatur, ein Byte in °C
TEMPERATURE_TIMEOUT = 0.012  # s; Telemetrie soll den Fahrbus nur kurz belegen
TEMPERATURE_MAX_AGE = 12.0    # s; nach fehlender Rückmeldung keinen alten Wert anzeigen
# Überlastschutz der Servos: ab Werk >80 % Last für 2 s -> nur noch 20 % Drehmoment. Der schwere Wagen braucht schon
# geradeaus 50-77 % (gemessen 05.12.), in Kurven mehr -> blieb nach ein paar Metern liegen. Erst bei Blockieren (100 %).
# Temperaturschutz bleibt an. Kalibrierknopf
OVERLOAD = 100        # % Last, ab der der Schutz zählt (Register 36)


def find_port():
    """Der Bus-Servo-Adapter (CH343, USB-ID 1a86:55d3)."""
    ports = glob.glob("/dev/serial/by-id/usb-1a86_USB_Single_Serial*")
    return ports[0] if ports else None


def s16(v):
    """Feetech-Vorzeichen: Betrag in Bit 0-14, Bit 15 = negativ."""
    m = min(abs(int(round(v))), 0x7FFF) | (0x8000 if v < 0 else 0)
    return [m & 0xFF, m >> 8]


def packet(sid, instr, params):
    p = [0xFF, 0xFF, sid, len(params) + 2, instr] + params
    return bytes(p + [(~sum(p[2:])) & 0xFF])


def wheel_steps(v, w):
    """Vorwärts m/s, Drehung rad/s (links +) -> Schritte/s je Rad (mit Vorzeichen des Einbaus)."""
    per_m = STEPS_REV / (math.pi * WHEEL_D)
    left, right = (v - w * TRACK / 2) * per_m, (v + w * TRACK / 2) * per_m
    k = max(abs(left), abs(right)) / MAX_STEPS
    if k > 1:  # zu schnell: beide gleich herunterskalieren, damit die Kurve stimmt
        left, right = left / k, right / k
    return SIGN[LEFT] * left, SIGN[RIGHT] * right


class Base:
    def __init__(self, port=None, serial_cls=None):
        if serial_cls is None:
            import serial
            serial_cls = serial.Serial
        self.port = port or find_port()
        self.s = serial_cls(self.port, 1000000, timeout=0.05)
        self.lock = threading.Lock()
        self._closed = threading.Event()
        self._temperatures = {LEFT: None, RIGHT: None}
        for sid in (LEFT, RIGHT):
            self.write(sid, 55, [0])    # EEPROM entsperren
            self.write(sid, 33, [1])    # Modus 1 = Rad (Drehzahl)
            self.write(sid, 36, [OVERLOAD])
            self.write(sid, 55, [1])
            self.write(sid, 41, [ACC])
            self.write(sid, 40, [1])    # Drehmoment an
        self.last = time.monotonic()
        self.moving = False
        self.set(0, 0)
        self._watchdog_thread = threading.Thread(target=self._watchdog, daemon=True)
        self._watchdog_thread.start()

    def write(self, sid, addr, data):
        with self.lock:
            self.s.write(packet(sid, 3, [addr] + data))
            time.sleep(0.002)
            self.s.read(64)  # Statusantwort verwerfen

    def set(self, left, right):
        """Beide Räder in einem Sammelbefehl (sonst fährt kurz nur eins an)."""
        params = [46, 2, LEFT] + s16(left) + [RIGHT] + s16(right)
        with self.lock:
            self.s.write(packet(0xFE, 0x83, params))
        self.moving = bool(left or right)

    def drive(self, v, w):
        self.last = time.monotonic()
        self.set(*wheel_steps(v, w))

    def stop(self):
        self.set(0, 0)

    def read(self, sid, addr, n, *, timeout=None):
        if not self.lock.acquire(blocking=timeout is None):
            return None
        try:
            previous_timeout = self.s.timeout
            if timeout is not None:
                self.s.timeout = timeout
            try:
                self.s.reset_input_buffer()
                self.s.write(packet(sid, 2, [addr, n]))
                time.sleep(0.003)
                reply = self.s.read(6 + n)
            finally:
                if timeout is not None:
                    self.s.timeout = previous_timeout
        finally:
            self.lock.release()
        if (len(reply) == 6 + n and reply[:4] == bytes((0xFF, 0xFF, sid, n + 2))
                and (sum(reply[2:]) & 0xFF) == 0xFF):
            return reply[5:-1]
        return None

    def _sample_temperature(self, sid):
        try:
            result = self.read(sid, TEMPERATURE_REGISTER, 1, timeout=TEMPERATURE_TIMEOUT)
        except OSError:
            return  # Die letzte gültige Rückmeldung läuft unabhängig für jedes Rad ab.
        if result is not None:
            self._temperatures[sid] = (time.monotonic(), result[0])

    def servo_temperatures(self):
        now = time.monotonic()
        celsius = [
            reading[1] if reading is not None and now - reading[0] <= TEMPERATURE_MAX_AGE else None
            for reading in (self._temperatures[LEFT], self._temperatures[RIGHT])
        ]
        return {"state": "ok" if any(value is not None for value in celsius) else "unavailable",
                "celsius": celsius}

    def _watchdog(self):
        n = 0
        next_wheel = LEFT
        while not self._closed.wait(0.1):
            if self.moving and time.monotonic() - self.last > WATCHDOG:
                self.stop()
            n += 1
            if self.moving and n % 5 == 0:  # Schutz ausgelöst (Status ≠ 0)? Drehmoment neu an statt liegenzubleiben
                for sid in (LEFT, RIGHT):
                    st = self.read(sid, 65, 1)
                    if st and st[0]:
                        print(f"[base] Servo {sid} Schutz ausgelöst (Status {st[0]:08b}), schalte Drehmoment neu an",
                              flush=True)
                        self.write(sid, 40, [0])
                        self.write(sid, 40, [1])
            elif n % 20 == 1:  # alle zwei Sekunden ein Rad, getrennt von der Schutzabfrage
                self._sample_temperature(next_wheel)
                next_wheel = RIGHT if next_wheel == LEFT else LEFT

    def close(self):
        self._closed.set()
        try:
            self.stop()
        finally:
            self._watchdog_thread.join()
            self.s.close()


class FakeSerial:
    def __init__(self, *a, **k):
        self.sent = []
        self.timeout = k.get("timeout")

    def write(self, data):
        self.sent.append(bytes(data))

    def read(self, n):
        return b""

    def reset_input_buffer(self):
        pass

    def close(self):
        pass


def selftest():
    global WATCHDOG
    # geradeaus: links rückwärts, rechts vorwärts, gleich schnell; 0,1 m/s bei 10 cm Rad = 1304 Schritte/s
    left, right = wheel_steps(0.1, 0.0)
    assert left < 0 < right and abs(left + right) < 1e-6 and abs(right - 0.1 * 4096 / (math.pi * WHEEL_D)) < 1e-6
    # links drehen auf der Stelle: beide Räder gleiches Vorzeichen im Servo-System
    left, right = wheel_steps(0.0, 1.0)
    assert left > 0 and right > 0
    # zu schnell: auf MAX_STEPS begrenzt, Verhältnis bleibt
    left, right = wheel_steps(5.0, 1.0)
    assert max(abs(left), abs(right)) <= MAX_STEPS + 1e-6 and abs(left) < abs(right)
    assert s16(-800) == [0x20, 0x83] and s16(800) == [0x20, 0x03]
    # Überlastschwelle wird beim Start gesetzt (Register 36), zwischen Entsperren und Sperren
    b0 = Base("fake", serial_cls=FakeSerial)
    writes = [(p[2], p[5], p[6]) for p in b0.s.sent if p[4] == 3]
    assert (LEFT, 36, OVERLOAD) in writes and (RIGHT, 36, OVERLOAD) in writes, writes
    # Notbremse: ohne neuen Befehl hält die Basis von selbst an
    WATCHDOG = 0.2
    b = Base("fake", serial_cls=FakeSerial)
    b.drive(0.2, 0.0)
    assert b.moving
    time.sleep(0.5)
    assert not b.moving, "Watchdog hat nicht angehalten"
    last = b.s.sent[-1]
    assert last[4] == 0x83 and last[-6:-1] == bytes([0, 0, RIGHT, 0, 0]), last
    print("ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        selftest()
        sys.exit()
    port = find_port()
    if not port:
        sys.exit("Kein Bus-Servo-Adapter gefunden (USB eingesteckt?)")
    b = Base(port)
    print("Fahrbasis an", port, "- Räder im Radmodus, stehen.")
    b.close()
