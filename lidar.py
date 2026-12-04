"""Slamtec RPLidar -> Robot.scan()-Format: [(winkel, distanz)], Winkel in rad, 0 = vorn, links positiv, Meter.

  uv run lidar.py          Modell/Zustand, dann laufend Abstände vorn/links/rechts/hinten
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


def to_bins(measures, offset=MOUNT_OFFSET):
    """[(qualität, grad im uhrzeigersinn, mm)] -> BINS Sektoren, je der kleinste Abstand."""
    best = [MAX_RANGE] * BINS
    for _, deg, mm in measures:
        d = mm / 1000
        if d < MIN_RANGE:
            continue
        a = wrap(-math.radians(deg) + offset)  # LiDAR dreht im Uhrzeigersinn, unser Vertrag gegen ihn
        i = int((a + math.pi) / (2 * math.pi) * BINS) % BINS
        best[i] = min(best[i], d)
    # ponytail: Sektor ohne Echo (schwarz, Glas) gilt als frei; bei Fehlfahrten hier "unbekannt = blockiert" setzen
    return [(bin_angle(i), best[i]) for i in range(BINS)]


def find_port():
    ports = glob.glob("/dev/serial/by-id/*") or glob.glob("/dev/ttyUSB*")
    if not ports:
        sys.exit("Kein LiDAR gefunden (USB eingesteckt?)")
    return ports[0]


class Lidar:
    def __init__(self, port=None):
        from rplidar import RPLidar
        port = port or find_port()
        for baud in BAUDS:
            dev = RPLidar(port, baudrate=baud, timeout=1)
            try:
                dev.clean_input()
                info = dev.get_info()
                if isinstance(info, dict):
                    break
            except Exception:
                pass
            dev.disconnect()
        else:
            sys.exit(f"LiDAR an {port} antwortet auf keiner Baudrate {BAUDS}")
        self.dev, self.baud, self.info = dev, baud, info
        self.health = dev.get_health()
        self.latest, self.stamp, self.count = None, 0.0, 0
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        self.dev.start_motor()
        for measures in self.dev.iter_scans(max_buf_meas=5000):
            self.latest, self.stamp = to_bins(measures), time.monotonic()
            self.count += 1

    def scan(self):
        if self.latest is None or time.monotonic() - self.stamp > STALE:
            return [(bin_angle(i), 0.0) for i in range(BINS)]
        return self.latest

    def close(self):
        self.dev.stop()
        self.dev.stop_motor()
        self.dev.disconnect()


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
            print(f"vorn {sector(s, 0):5.2f} m  links {sector(s, 90):5.2f}  rechts {sector(s, -90):5.2f}  "
                  f"hinten {sector(s, 180):5.2f}   {hz:4.1f} Scans/s", flush=True)
    except KeyboardInterrupt:
        lidar.close()
