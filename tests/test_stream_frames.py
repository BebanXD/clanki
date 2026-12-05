import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

import cv2
import numpy as np

from real_robot import JpegStream, STREAM_WIDTH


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
