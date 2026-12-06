import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from unittest.mock import Mock, patch

import cv2
import numpy as np

from real_robot import JpegStream, STREAM_FPS, STREAM_WIDTH, serve
from robot import FakeRobot


class SharedStreamTest(unittest.TestCase):
    def test_viewers_share_one_encoded_frame_and_get_the_next_update(self):
        image = np.zeros((480, 960, 3), dtype=np.uint8)
        render = Mock(return_value=image)
        stream = JpegStream(render, object())
        render.assert_not_called()
        barrier = threading.Barrier(2)

        def watch():
            barrier.wait(timeout=2)
            return stream.frame()

        with patch("real_robot.time.monotonic", return_value=10) as clock:
            with ThreadPoolExecutor(max_workers=2) as pool:
                viewers = [pool.submit(watch) for _ in range(2)]
                first, second = [v.result(timeout=3) for v in viewers]
            self.assertIs(first, second)
            render.assert_called_once()
            header, data = first.split(b"\r\n\r\n", 1)
            self.assertIn(b"Content-Length: %d" % len(data[:-2]), header)
            decoded = cv2.imdecode(np.frombuffer(data[:-2], dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(decoded.shape[1], STREAM_WIDTH)
            clock.return_value += 1
            image.fill(255)
            self.assertNotEqual(stream.frame(), first)
            self.assertEqual(render.call_count, 2)

    def test_snapshot_and_legacy_viewers_share_latest_payload_without_history(self):
        image = np.zeros((24, 32, 3), dtype=np.uint8)
        render = Mock(return_value=image)
        stream = JpegStream(render, object())

        with patch("real_robot.time.monotonic", return_value=10.0) as clock:
            snapshot = stream.jpeg()
            legacy = stream.frame()
            self.assertTrue(snapshot.startswith(b"\xff\xd8"))
            self.assertTrue(snapshot.endswith(b"\xff\xd9"))
            head, payload = legacy.split(b"\r\n\r\n", 1)
            self.assertTrue(head.startswith(b"--frame\r\n"))
            self.assertIn(b"Content-Length: %d" % len(snapshot), head)
            self.assertEqual(payload, snapshot + b"\r\n")
            render.assert_called_once()

            clock.return_value += .5 / STREAM_FPS
            image.fill(100)
            self.assertIs(stream.jpeg(), snapshot)
            self.assertIs(stream.frame(), legacy)
            render.assert_called_once()

            # An idle client skips unseen intermediate captures rather than receiving a backlog.
            clock.return_value += 4 / STREAM_FPS
            image.fill(255)
            latest_legacy = stream.frame()
            latest_snapshot = stream.jpeg()
            self.assertIs(stream.jpeg(), latest_snapshot)
            self.assertIs(stream.frame(), latest_legacy)
            self.assertEqual(latest_legacy.split(b"\r\n\r\n", 1)[1], latest_snapshot + b"\r\n")
            decoded = cv2.imdecode(np.frombuffer(latest_snapshot, dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertTrue(np.all(decoded == 255))
            self.assertEqual(render.call_count, 2)


class SnapshotHTTPTest(unittest.TestCase):
    def setUp(self):
        self.robot = FakeRobot()
        self.robot.table_watchers = 0
        self.front = Mock(return_value=np.full((24, 32, 3), 20, dtype=np.uint8))
        self.table = Mock(return_value=np.full((24, 32, 3), 100, dtype=np.uint8))
        self.map = Mock(return_value=np.full((24, 32, 3), 220, dtype=np.uint8))
        for name, view in (("compose", self.front), ("compose_table", self.table), ("compose_map", self.map)):
            self.enterContext(patch(f"real_robot.{name}", view))

    def start_server(self):
        server = serve(self.robot, 0, host="::1")
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.port = server.server_port

    def request(self, route):
        conn = HTTPConnection("::1", self.port, timeout=3)
        try:
            conn.request("GET", route)
            reply = conn.getresponse()
            return reply.status, reply.headers, reply.read()
        finally:
            conn.close()

    def test_snapshot_routes_return_uncached_raw_jpegs(self):
        self.start_server()
        for route, shade in (("/front.jpg", 20), ("/table.jpg", 100), ("/map.jpg", 220)):
            with self.subTest(route=route):
                status, headers, data = self.request(route)
                self.assertEqual(status, 200)
                self.assertEqual(headers.get_content_type(), "image/jpeg")
                self.assertIn("no-store", headers["Cache-Control"])
                self.assertEqual(int(headers["Content-Length"]), len(data))
                self.assertTrue(data.startswith(b"\xff\xd8"))
                image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                self.assertIsNotNone(image)
                np.testing.assert_allclose(image, shade, atol=2)

    def test_snapshot_returns_503_when_rendering_fails(self):
        self.front.side_effect = RuntimeError("Test camera unavailable")
        self.start_server()
        status, headers, _ = self.request("/front.jpg")
        self.assertEqual(status, 503)
        self.assertIn("no-store", headers["Cache-Control"])

    def test_table_snapshot_activates_background_tool_recognition_in_on_mode(self):
        self.robot.vision_mode = "on"
        called = threading.Event()
        self.robot.tools = Mock(side_effect=lambda **_kwargs: called.set())
        self.enterContext(patch("real_robot.TABLE_REFRESH", .02))
        self.start_server()
        self.assertEqual(self.request("/front.jpg")[0], 200)
        self.assertEqual(self.request("/map.jpg")[0], 200)
        self.assertFalse(called.wait(.06))

        self.assertEqual(self.request("/table.jpg")[0], 200)
        self.assertTrue(called.wait(1), "Table snapshots no longer trigger tool recognition")
        self.assertEqual(self.robot.table_watchers, 0)
