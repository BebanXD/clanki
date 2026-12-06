import json
import unittest
from contextlib import closing
from http.client import HTTPConnection
from unittest.mock import Mock, call, patch

from real_robot import serve
from robot import FakeRobot


class HeaderVolumeTests(unittest.TestCase):
    def setUp(self):
        self.volume = Mock(spec_set=["snapshot", "set_percent"])
        self.enterContext(patch("real_robot.OutputVolume", return_value=self.volume))
        self.server = serve(FakeRobot(), 0, host="::1")
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def request(self, method="GET", path="/volume", body=None, media_type="application/json"):
        with closing(HTTPConnection("::1", self.server.server_port, timeout=3)) as connection:
            connection.request(method, path, body, {"Content-Type": media_type})
            with connection.getresponse() as response:
                return response.status, response.read()

    def test_shared_header_exposes_the_volume_slider(self):
        for path in ("/drive", "/system"):
            with self.subTest(path=path):
                status, page = self.request(path=path)
                self.assertEqual(status, 200)
                self.assertIn(b'id="clanki-volume"', page)
                self.assertIn(b'id="clanki-volume-slider"', page)
        self.volume.snapshot.assert_not_called()
        self.volume.set_percent.assert_not_called()

    def test_read_and_change_volume_including_both_boundaries(self):
        state = {"percent": 38, "muted": True}
        self.volume.snapshot.side_effect = lambda: dict(state)

        def set_percent(percent):
            state.update(percent=percent, muted=(percent == 0))
            return dict(state)

        self.volume.set_percent.side_effect = set_percent
        status, body = self.request()
        self.assertEqual((status, json.loads(body)), (200, {"percent": 38, "muted": True}))
        for percent in (0, 100):
            with self.subTest(percent=percent):
                status, body = self.request("POST", body=json.dumps({"percent": percent}))
                expected = {"percent": percent, "muted": percent == 0}
                self.assertEqual((status, json.loads(body)), (200, expected))
                status, body = self.request()
                self.assertEqual((status, json.loads(body)), (200, expected))
        self.assertEqual(self.volume.set_percent.call_args_list, [call(0), call(100)])

    def test_invalid_requests_are_rejected_before_backend_access(self):
        for body in (b"", b"{", b"[]", b"{}", b'{"percent": true}', b'{"percent": "20"}',
                     b'{"percent": 20.0}', b'{"percent": -1}', b'{"percent": 101}',
                     b'{"percent": 40, "muted": false}'):
            with self.subTest(body=body):
                status, error = self.request("POST", body=body)
                self.assertEqual(status, 400)
                self.assertIn("error", json.loads(error))
        status, _ = self.request("POST", body=b'{"percent": 50}', media_type="text/plain")
        self.assertEqual(status, 415)
        self.volume.snapshot.assert_not_called()
        self.volume.set_percent.assert_not_called()

    def test_volume_backend_unavailable(self):
        self.volume.snapshot.side_effect = RuntimeError("Audioausgabe nicht verfügbar")
        self.volume.set_percent.side_effect = RuntimeError("Audioausgabe nicht verfügbar")
        for method, body in (("GET", None), ("POST", b'{"percent": 21}')):
            with self.subTest(method=method):
                status, error = self.request(method, body=body)
                self.assertEqual(status, 503)
                self.assertIn("error", json.loads(error))


if __name__ == "__main__":
    unittest.main()
