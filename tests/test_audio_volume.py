import subprocess
import unittest
from unittest.mock import patch

from audio_volume import CACHE_SECONDS, DEFAULT_SINK, OutputVolume, UNAVAILABLE


class OutputVolumeTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.volume = OutputVolume(clock=lambda: self.now)
        patcher = patch("audio_volume.subprocess.run")
        self.addCleanup(patcher.stop)
        self.run = patcher.start()

    def test_reads_mute_and_caches_a_copy(self):
        self.run.return_value.stdout = b"Volume: 0.43 [MUTED]\n"

        first = self.volume.snapshot()
        self.assertEqual(first, {"percent": 43, "muted": True})
        first["percent"] = 20
        self.assertEqual(self.volume.snapshot()["percent"], 43)
        self.assertEqual(self.run.call_count, 1)
        self.assertEqual(self.run.call_args.args[0], ["wpctl", "get-volume", DEFAULT_SINK])

        self.now += CACHE_SECONDS
        self.run.return_value.stdout = b"Volume: 1.12\n"
        self.assertEqual(self.volume.snapshot(), {"percent": 100, "muted": False})
        self.assertEqual(self.run.call_count, 2)

    def test_sets_gain_without_unmuting_and_reads_back(self):
        self.run.return_value.stdout = b"Volume: 0.25 [MUTED]\n"
        self.volume.snapshot()
        self.run.reset_mock()
        self.run.return_value.stdout = b"Volume: 0.00 [MUTED]\n"

        self.assertEqual(self.volume.set_percent(0), {"percent": 0, "muted": True})
        self.assertEqual([call.args[0] for call in self.run.call_args_list], [
            ["wpctl", "set-volume", DEFAULT_SINK, "0%", "--limit", "1.0"],
            ["wpctl", "get-volume", DEFAULT_SINK],
        ])
        self.assertEqual(self.volume.snapshot(), {"percent": 0, "muted": True})
        self.assertEqual(self.run.call_count, 2)

    def test_invalid_values_do_not_call_wireplumber(self):
        for value in (True, False, None, "20", 20.0, -1, 101):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.volume.set_percent(value)
        self.run.assert_not_called()

    def test_unavailable_sink_is_reported_without_repeating_cached_errors(self):
        self.run.side_effect = subprocess.TimeoutExpired(["wpctl"], 1)
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, UNAVAILABLE):
                self.volume.snapshot()
        self.assertEqual(self.run.call_count, 1)

        self.now += CACHE_SECONDS
        self.run.side_effect = None
        self.run.return_value.stdout = b"Device unavailable\n"
        with self.assertRaisesRegex(RuntimeError, UNAVAILABLE):
            self.volume.snapshot()
        self.assertEqual(self.run.call_count, 2)

    def test_failed_set_does_not_leave_older_snapshot_cached(self):
        self.run.return_value.stdout = b"Volume: 0.25\n"
        self.assertEqual(self.volume.snapshot()["percent"], 25)
        self.run.side_effect = subprocess.CalledProcessError(1, ["wpctl"], stderr=b"private diagnostics")
        with self.assertRaisesRegex(RuntimeError, UNAVAILABLE):
            self.volume.set_percent(60)

        self.run.side_effect = None
        self.run.return_value.stdout = b"Volume: 0.43\n"
        self.assertEqual(self.volume.snapshot()["percent"], 43)


if __name__ == "__main__":
    unittest.main()
