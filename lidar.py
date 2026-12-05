"""Slamtec RPLidar -> Robot.scan()-Format: [(winkel, distanz)], Winkel in rad, 0 = vorn, links positiv, Meter.

  uv run lidar.py          Modell/Zustand, dann laufend Abstände + nächstes Objekt (0° = vorn, + = links)
  uv run lidar.py test     Selbsttest der Umrechnung (ohne Gerät)
"""
import glob
import math
import sys
import threading
import time

BAUDS = (460800, 256000, 115200, 1000000)  # C1, A2M12/A3, A1/A2M8, S2: wird der Reihe nach probiert
MOUNT_OFFSET = 0.0  # Kalibrierknopf: um so viel rad ist die 0°-Marke des LiDAR gegen "vorn" gedreht (links positiv)
MIN_RANGE = 0.15    # Kalibrierknopf: näher = eigener Rahmen/Arm, ignorieren
MAX_RANGE = 8.0     # Sektor ohne Messung gilt als frei bis hierhin
STALE = 0.5         # s; älterer Scan -> überall 0 m, damit der Roboter anhält statt blind zu fahren
BINS = 72           # 5°-Sektoren, wie FakeRobot


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def bin_angle(i):
    return math.radians(i * 360 / BINS - 180 + 180 / BINS)  # Sektormitte


_BIN_ANGLES = tuple(bin_angle(i) for i in range(BINS))


def _scan_data(measures, offset=MOUNT_OFFSET):
    """Ein Umlauf liefert die Sektoren, die belegten Messweiten und die Rohpunkte für SLAM."""
    best = [MAX_RANGE] * BINS
    observed = [math.inf] * BINS
    points = []
    returns = 0
    for quality, deg, mm in measures:
        if mm == 0 or not math.isfinite(deg):
            continue
        d = mm / 1000
        a = wrap(-math.radians(deg) + offset)  # LiDAR dreht im Uhrzeigersinn, unser Vertrag gegen ihn
        i = int((a + math.pi) / (2 * math.pi) * BINS) % BINS
        valid_distance = math.isfinite(d) and d >= MIN_RANGE
        if d > 0:
            returns += 1
        if valid_distance:
            points.append((a, d))
            if d < best[i]:
                best[i] = d
        if valid_distance and 0 < quality <= 63 and 0 <= deg < 360:
            if d < observed[i]:
                observed[i] = d
        else:
            observed[i] = 0.0  # Auch ein weiteres, ferneres Echo gibt diesen Sektor nicht frei.
    measured = [(a, min(d, MAX_RANGE) if d != math.inf else 0.0) for a, d in zip(_BIN_ANGLES, observed)]
    return list(zip(_BIN_ANGLES, best)), measured, points, returns


def to_bins(measures, offset=MOUNT_OFFSET):
    """Bisherige Scanansicht: kleinster Abstand je Sektor, fehlendes Echo zählt als MAX_RANGE."""
    return _scan_data(measures, offset)[0]


def to_points(measures, offset=MOUNT_OFFSET):
    """[(qualität, grad im uhrzeigersinn, mm)] -> [(winkel rad, links +, distanz m)], ohne eigenen Rahmen.
    Für die Kartierung (slam.py), die jeden einzelnen Messpunkt braucht."""
    return _scan_data(measures, offset)[2]


def candidate_ports():
    """Alle USB-Seriell-Ports; der RoArm hängt ggf. auch dran, darum wird jeder probiert."""
    # ohne den Bus-Servo-Adapter der Fahrbasis (CH343, 1a86): LiDAR-Befehle haben auf dem Servo-Bus nichts verloren
    ports = [p for p in glob.glob("/dev/serial/by-id/*") if "1a86" not in p] or glob.glob("/dev/ttyUSB*")
    if not ports:
        sys.exit("Kein LiDAR gefunden (USB eingesteckt?)")
    return ports


STOP, SCAN, GET_INFO, GET_HEALTH = b"\xa5\x25", b"\xa5\x20", b"\xa5\x50", b"\xa5\x52"
DESCRIPTOR = b"\xa5\x5a"


def parse(buf):
    """Standard-Scan-Bytes -> ([(neue_runde, qualität, grad, mm)], unverbrauchter Rest).
    Je Messpunkt 5 Byte; passt ein Byte nicht (Prüfbits), wird um eins weitergerückt, bis es wieder passt."""
    out, i = [], 0
    while len(buf) - i >= 5:
        b0, b1, b2, b3, b4 = buf[i:i + 5]
        new = b0 & 1
        if new == (b0 >> 1) & 1 or not b1 & 1:
            i += 1
            continue
        out.append((bool(new), b0 >> 2, ((b1 >> 1) | (b2 << 7)) / 64, (b3 | (b4 << 8)) / 4))
        i += 5
    return out, buf[i:]


def request(s, cmd, size, tries=3):
    """Befehl schicken, Antwort (Deskriptor + size Byte Daten) lesen; None, wenn nichts Passendes kommt.
    Scannt der LiDAR noch (z. B. vom vorigen Prozess), laufen nach STOP noch Messdaten nach: darum
    warten, Puffer leeren und notfalls wiederholen."""
    for _ in range(tries):
        s.write(STOP)
        time.sleep(0.2)
        s.reset_input_buffer()
        s.write(cmd)
        r = s.read(7 + size)
        if len(r) == 7 + size and r[:2] == DESCRIPTOR:
            return r[7:]
    return None


class Lidar:
    def __init__(self, port=None):
        import serial
        found = None
        for port in ([port] if port else candidate_ports()):
            for baud in BAUDS:
                s = serial.Serial(port, baud, timeout=1)
                s.dtr = False  # A1: DTR low = Motor an; C1 ignoriert es
                info = request(s, GET_INFO, 20)
                if info:
                    found = port
                    break
                s.close()
            if found:
                break
        else:
            sys.exit(f"Kein LiDAR antwortet (Baudraten {BAUDS})")
        self.port = found
        # ponytail: A2/A3 brauchen zusätzlich einen PWM-Befehl für den Motor; nur C1 (+A1) getestet
        self.s, self.baud = s, baud
        self.info = {"model": info[0], "firmware": (info[2], info[1]), "hardware": info[3]}
        health = request(s, GET_HEALTH, 3)
        self.health = ("Good", "Warning", "Error")[health[0]] if health else "?"
        self.latest, self.points, self.stamp, self.count, self.errors = None, [], 0.0, 0, 0
        self._measured = None
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:  # Lesefehler nicht sterben lassen: Scan neu starten
            try:
                self.s.timeout = 3  # Motor braucht nach dem Scan-Befehl ~2 s Anlauf
                if request(self.s, SCAN, 0) is None:
                    raise IOError("kein Scan-Deskriptor")
                buf, measures, started = b"", [], None
                while True:
                    read_started = time.monotonic()
                    chunk = self.s.read(1000)
                    if not chunk:
                        raise IOError("keine Daten")
                    nodes, buf = parse(buf + chunk)
                    for new, q, deg, mm in nodes:
                        if new:
                            if started is not None:  # erstes Teilstück nach Start/Verbindungsfehler verwerfen
                                self._publish(measures, started)
                            measures, started = [], read_started
                        if started is not None:
                            measures.append((q, deg, mm))
            except Exception as e:
                self._measured = None
                self.errors += 1
                print(f"LiDAR-Lesefehler, starte neu: {e}", file=sys.stderr, flush=True)
                time.sleep(0.2)

    def _publish(self, measures, started):
        scan, measured, points, returns = _scan_data(measures)
        if returns > 5:
            self.latest, self.points, self.stamp = scan, points, time.monotonic()
            self.count += 1
            self._measured = started, measured  # Messbeginn und Freiräume atomar für die Fahrsteuerung
        else:
            self._measured = None

    def scan(self, *, measured=False):
        """72 Sektoren. Mit measured=True zählt nur bestätigter Freiraum desselben frischen Umlaufs.
        Einzelne Strahlen ohne Echo bleiben unberücksichtigt. Ein Sektor ohne bestätigten Treffer
        oder mit einem zu nahen oder unzuverlässigen Treffer liefert null, ebenso ein veralteter Scan."""
        if measured:
            snapshot = self._measured
            if snapshot is not None and time.monotonic() - snapshot[0] <= STALE:
                return snapshot[1]
            return [(a, 0.0) for a in _BIN_ANGLES]
        if self.latest is None or time.monotonic() - self.stamp > STALE:
            return [(a, 0.0) for a in _BIN_ANGLES]
        return self.latest

    def close(self):
        self.s.write(STOP)
        self.s.close()


def sector(scan, center_deg, width_deg=30):
    return min(d for a, d in scan if abs(wrap(a - math.radians(center_deg))) <= math.radians(width_deg / 2))


def selftest():
    s = to_bins([(15, 0.0, 1000), (15, 90.0, 2000), (15, 270.0, 500), (15, 180.0, 100)])
    assert abs(sector(s, 0, 10) - 1.0) < 1e-9          # 0° = vorn
    assert abs(sector(s, -90, 10) - 2.0) < 1e-9        # 90° im Uhrzeigersinn = rechts = negativ
    assert abs(sector(s, 90, 10) - 0.5) < 1e-9         # 270° im Uhrzeigersinn = links
    assert sector(s, 180, 10) == MAX_RANGE             # 10 cm = eigener Rahmen, ignoriert
    s = to_bins([(15, 0.0, 1000)], offset=math.radians(90))
    assert abs(sector(s, 90, 10) - 1.0) < 1e-9         # Einbau um 90° gedreht
    # Parser: zwei Messpunkte (0° 1000 mm neue Runde, 90° 2000 mm), davor ein Störbyte, danach ein halber Punkt
    def node(new, deg, mm):
        q6, q2 = int(deg * 64), int(mm * 4)
        return bytes([(15 << 2) | (0 if new else 2) | new, ((q6 & 0x7F) << 1) | 1, q6 >> 7, q2 & 0xFF, q2 >> 8])
    nodes, rest = parse(b"\x07" + node(1, 0, 1000) + node(0, 90, 2000) + b"\x3e\x01")
    assert nodes == [(True, 15, 0.0, 1000.0), (False, 15, 90.0, 2000.0)], nodes
    assert rest == b"\x3e\x01"
    print("ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        selftest()
        sys.exit()
    lidar = Lidar(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"Modell-Nr. {lidar.info['model']}, Firmware {lidar.info['firmware']}, "
          f"Hardware {lidar.info['hardware']}, {lidar.baud} Baud, Zustand {lidar.health}", flush=True)
    t0 = time.monotonic()
    try:
        while True:
            time.sleep(0.5)
            s = lidar.scan()
            hz = lidar.count / (time.monotonic() - t0)
            a, d = min(s, key=lambda p: p[1])
            print(f"vorn {sector(s, 0):5.2f} m  links {sector(s, 90):5.2f}  rechts {sector(s, -90):5.2f}  "
                  f"hinten {sector(s, 180):5.2f}   nächstes: {math.degrees(a):+4.0f}° in {d:4.2f} m"
                  f"   {hz:4.1f} Scans/s", flush=True)
    except KeyboardInterrupt:
        lidar.close()
