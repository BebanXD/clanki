import math
import unittest
from unittest.mock import Mock, patch

from lidar import BINS, MAX_RANGE, STALE, Lidar, sector


def node(deg, mm=1000, *, new=False):
    q6, q2 = round(deg * 64), round(mm * 4)
    return bytes([(15 << 2) | (1 if new else 2), ((q6 & 0x7f) << 1) | 1, q6 >> 7, q2 & 255, q2 >> 8])


class MeasuredLidarTest(unittest.TestCase):
    def setUp(self):
        self.lidar = Lidar.__new__(Lidar)
        self.lidar.latest = self.lidar._measured = None
        self.lidar.points = []
        self.lidar.stamp = self.lidar.count = self.lidar.errors = 0
        self.now = 10.0
        clock = patch("lidar.time.monotonic", side_effect=lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)

    def test_unknown_minimum_and_maximum_from_one_revolution(self):
        self.lidar._publish([(12, 177, 9500), (12, 178, 8500), (12, 2, 900),
                             (12, 3, 500), (12, 90, 1300), (12, 270, 750)], self.now)
        proven, old = self.lidar.scan(measured=True), self.lidar.scan()
        self.assertEqual(len(proven), BINS)
        self.assertEqual([a for a, _ in proven], [a for a, _ in old])
        self.assertEqual(sector(proven, -177.5, 2), MAX_RANGE)
        self.assertEqual(sector(proven, -2.5, 2), .5)
        self.assertEqual(sector(proven, 122.5, 2), 0)
        self.assertEqual(sector(old, 122.5, 2), MAX_RANGE)
        self.assertEqual(len(self.lidar.points), 6)

    def test_unreliable_or_near_observation_blocks_a_far_return_in_the_same_sector(self):
        for quality, mm in ((0, 1000), (15, 140), (15, -1), (15, math.inf), (15, math.nan)):
            for bad_first in (True, False):
                with self.subTest(quality=quality, mm=mm, bad_first=bad_first):
                    pair = [(quality, 177, mm), (15, 178, 2000)]
                    self.lidar._publish((pair if bad_first else pair[::-1]) + [(15, 2, 700)] * 6, self.now)
                    self.assertEqual(sector(self.lidar.scan(measured=True), -177.5, 2), 0)

    def test_missing_echo_neither_grants_nor_revokes_clearance(self):
        missing, hit = (0, 177, 0), (15, 178, 2000)
        for echoes, expected in (([missing], 0), ([missing, hit], 2), ([hit, missing], 2)):
            with self.subTest(echoes=echoes):
                self.lidar._publish(echoes + [(15, 2, 700)] * 6, self.now)
                self.assertEqual(sector(self.lidar.scan(measured=True), -177.5, 2), expected)

    def test_measurement_age_starts_at_first_read_of_revolution(self):
        measures = [(15, 177, 1800)] * 7
        self.lidar._publish(measures, self.now)
        self.assertEqual(max(d for _, d in self.lidar.scan(measured=True)), 1.8)
        self.now += STALE + .001
        self.assertTrue(all(d == 0 for _, d in self.lidar.scan(measured=True)))
        # Ein langer Lesevorgang darf alte Echos nicht mit dem Veröffentlichungszeitpunkt auffrischen.
        self.lidar._publish(measures, self.now - STALE - .01)
        self.assertEqual(max(d for _, d in self.lidar.scan(measured=True)), 0)
        self.assertEqual(sector(self.lidar.scan(), -177.5, 2), 1.8)

    def test_serial_reader_discards_startup_fragment_and_never_joins_sparse_revolutions(self):
        class EndOfTest(BaseException):
            pass

        chunks = [node(177) * 7 + node(2, new=True),
                  node(2) * 6 + node(177, new=True),
                  node(177) * 3 + node(177, new=True),
                  node(177) * 3 + node(177, new=True)]
        snapshots = []

        def read(_size):
            snapshots.append([d for _, d in self.lidar.scan(measured=True) if d])
            if not chunks:
                raise EndOfTest()
            return chunks.pop(0)

        self.lidar.s = Mock(read=read)
        with patch("lidar.request", return_value=b""), self.assertRaises(EndOfTest):
            self.lidar._run()
        self.assertEqual(snapshots, [[], [], [1.0], [], []])
        self.assertEqual(self.lidar.count, 1)

    def test_read_failure_revokes_clearance_before_reconnect(self):
        self.lidar._publish([(15, 177, 1500)] * 7, self.now)
        self.lidar.s = Mock()
        self.lidar.s.read.return_value = b""
        with (patch("lidar.request", return_value=b""), patch("lidar.time.sleep", side_effect=KeyboardInterrupt),
              patch("builtins.print"), self.assertRaises(KeyboardInterrupt)):
            self.lidar._run()
        self.assertEqual(self.lidar.errors, 1)
        self.assertTrue(all(d == 0 for _, d in self.lidar.scan(measured=True)))
