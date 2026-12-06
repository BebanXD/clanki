import unittest
from unittest.mock import patch

from base import Base, FakeSerial, LEFT, RIGHT, TEMPERATURE_MAX_AGE, TEMPERATURE_TIMEOUT, packet


class ReplySerial(FakeSerial):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reply = b""
        self.read_timeout = None

    def read(self, size):
        self.read_timeout = self.timeout
        return self.reply[:size]


class DriveTemperaturesTest(unittest.TestCase):
    def setUp(self):
        with patch("base.threading.Thread"):
            self.base = Base("fake", serial_cls=ReplySerial)
        self.serial = self.base.s
        self.serial.sent.clear()

    def test_reads_each_id_and_keeps_temperatures_in_wheel_order(self):
        self.serial.reply = packet(RIGHT, 0, [27])
        self.base._sample_temperature(RIGHT)
        self.serial.reply = packet(LEFT, 4, [64])  # Statuswarnung mit gültigem Temperaturbyte
        self.base._sample_temperature(LEFT)
        self.assertEqual(self.serial.sent, [packet(RIGHT, 2, [63, 1]), packet(LEFT, 2, [63, 1])])
        self.assertEqual(self.serial.read_timeout, TEMPERATURE_TIMEOUT)
        self.assertEqual(self.serial.timeout, 0.05)

        with self.base.lock:  # UI liest auch bei belegtem Bus ausschließlich zwischengespeicherte Daten.
            self.assertEqual(self.base.servo_temperatures(), {"state": "ok", "celsius": [64, 27]})
        self.assertEqual(len(self.serial.sent), 2)

    def test_disregards_invalid_reply_and_expires_each_wheel_independently(self):
        with patch("base.time.monotonic", return_value=100) as clock:
            self.serial.reply = packet(LEFT, 0, [28])
            self.base._sample_temperature(LEFT)
            clock.return_value += TEMPERATURE_MAX_AGE - 2
            self.serial.reply = packet(RIGHT, 0, [34])
            self.base._sample_temperature(RIGHT)
            for reply in (packet(RIGHT, 0, [22]), packet(LEFT, 0, [99])[:-1] + b"\0", b""):
                self.serial.reply = reply
                self.base._sample_temperature(LEFT)
            clock.return_value += 3
            self.assertEqual(self.base.servo_temperatures(), {"state": "ok", "celsius": [None, 34]})
            clock.return_value += TEMPERATURE_MAX_AGE
            self.assertEqual(self.base.servo_temperatures(), {"state": "unavailable", "celsius": [None, None]})

    def test_skips_poll_while_drive_command_owns_serial_port(self):
        with self.base.lock:
            self.base._sample_temperature(LEFT)
        self.assertEqual(self.serial.sent, [])
