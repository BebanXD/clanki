import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import real_robot
import vision
from robot import DETECTION_FPS_DEFAULT


class EndOfReplay(BaseException):
    pass


class Clock:
    def __init__(self):
        self.now = 10.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, delay):
        self.sleeps.append(delay)
        self.now += delay


class DetectionCadenceTest(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.robot = real_robot.RealRobot.__new__(real_robot.RealRobot)
        self.robot._follow_mode = SimpleNamespace(appearance="white_cap")
        self.robot.detection_fps = DETECTION_FPS_DEFAULT
        self.robot.vision_mode = "on"
        self.robot._vision_lock = threading.Lock()
        self.robot._vision_generation = 0
        self.robot._update_front = Mock()
        self.starts = []

    def replay(self, count, capture=None, infer=None):
        detector = Mock()
        calls = 0

        def grab():
            nonlocal calls
            calls += 1
            if calls > count:
                raise EndOfReplay
            return capture(calls) if capture else (calls, self.clock.now)

        def detect(frame, **kwargs):
            self.starts.append(self.clock.now)
            if infer:
                infer(frame)
            return []

        detector.detect.side_effect = detect
        with patch.object(real_robot, "time", self.clock), patch.object(vision, "Vision", return_value=detector), \
                patch.object(vision, "open_source", return_value=grab) as source, self.assertRaises(EndOfReplay):
            self.robot._watch_front()
        self.assertEqual(source.call_args.kwargs["frame_rate"](), self.robot.detection_fps)
        self.assertEqual(source.call_args.kwargs["max_age"], real_robot.PERSON_STALE)

    def test_slow_capture_and_inference_never_trigger_a_catchup_burst(self):
        def capture(n):
            if n == 2:
                self.clock.now += 0.4  # wartet auf die Kamera
            return n, self.clock.now

        def infer(n):
            self.clock.now += 0.6 if n == 3 else 0.03

        self.replay(5, capture, infer)
        for index, expected in enumerate([1 / 3 + 0.4, 1 / 3, 0.6, 1 / 3]):
            self.assertAlmostEqual(self.starts[index + 1] - self.starts[index], expected)
        self.assertEqual(self.robot._update_front.call_count, 5)

    def test_live_rate_recomputes_waits_at_both_bounds(self):
        def infer(n):
            self.robot.detection_fps = 2 if n == 1 else 8
        self.replay(4, infer=infer)
        for index, expected in enumerate([0.5, 0.125, 0.125]):
            self.assertAlmostEqual(self.starts[index + 1] - self.starts[index], expected)
        self.assertTrue(all(delay > 0 for delay in self.clock.sleeps))

    def test_duplicate_old_future_and_missing_images_never_reach_inference(self):
        def capture(n):
            return [(1, 10.0), (2, 10.0), (3, self.clock.now - 0.81),
                    (4, self.clock.now + 0.01), (None, self.clock.now), (6, self.clock.now)][n - 1]
        self.replay(6, capture)
        self.assertEqual([call.args[0] for call in self.robot._update_front.call_args_list], [1, 6])
        self.assertEqual(len(self.starts), 2)

    def test_lowering_rate_during_capture_does_not_run_an_early_inference(self):
        self.robot.detection_fps = 8

        def capture(n):
            if n == 2:
                self.clock.now += 0.02
                self.robot.detection_fps = 2
            return n, self.clock.now

        self.replay(3, capture)
        self.assertEqual([call.args[0] for call in self.robot._update_front.call_args_list], [1, 3])
        self.assertAlmostEqual(self.starts[1] - self.starts[0], 0.5)

    def test_late_inference_result_is_not_published(self):
        self.replay(1, infer=lambda _: self.clock.sleep(0.81))
        self.robot._update_front.assert_not_called()


    def test_idle_vision_modes_keep_the_raw_frame_and_skip_detection(self):
        for mode in ("auto", "off"):
            with self.subTest(mode=mode):
                self.robot.vision_mode = mode
                self.robot.vision_brain = None
                self.robot.front_calibrating = False
                grab = Mock(side_effect=[("raw", self.clock.now), EndOfReplay])
                with patch.object(real_robot, "time", self.clock), patch.object(vision, "Vision") as model, \
                        patch.object(vision, "open_source", return_value=grab), self.assertRaises(EndOfReplay):
                    self.robot._watch_front()
                model.assert_not_called()
                self.assertEqual(self.robot.front_view, ("raw", [], None))
                self.assertFalse(self.robot.front_active)


class CameraCaptureTest(unittest.TestCase):
    def setUp(self):
        self.cam = Mock(sensor_modes=[], sensor_resolution=(1640, 1232))
        self.picamera = SimpleNamespace(Picamera2=Mock(return_value=self.cam))

    def test_pi_sets_sensor_rate_live_and_copies_only_fresh_unique_requests(self):
        rate = 3
        # Bootuhr 110s, monotone Prozessuhr 10s (z.B. nach Standby).
        clock = SimpleNamespace(monotonic=lambda: 10, CLOCK_BOOTTIME=7,
                                clock_gettime_ns=lambda _: 110_000_000_000)
        sensor_times = [109_900_000_000, 109_900_000_000, None, 111_000_000_000,
                        109_950_000_000]
        requests = []
        for value in [108_000_000_000] + sensor_times:
            request = Mock()
            request.get_metadata.return_value = {"SensorTimestamp": value} if value is not None else {}
            request.make_array.return_value = "image"
            requests.append(request)
        self.cam.capture_request.side_effect = requests
        with patch.dict(sys.modules, picamera2=self.picamera), patch.object(vision, "time", clock):
            grab = vision.open_source(["--cam", "pi0"], timestamped=True, frame_rate=lambda: rate,
                                      max_age=real_robot.PERSON_STALE)
            self.assertEqual(self.cam.create_video_configuration.call_args.kwargs["controls"],
                             {"FrameDurationLimits": (333333, 333333)})
            self.assertIsNone(grab()[0])  # zu alt
            self.assertEqual(grab(), ("image", 9.9))
            rate = 8
            for _ in range(3):
                self.assertIsNone(grab()[0])  # nochmals derselbe, fehlender und zukünftiger Zeitstempel
            self.assertEqual(grab(), ("image", 9.95))
        self.cam.set_controls.assert_called_once_with({"FrameDurationLimits": (125000, 125000)})
        self.assertEqual([req.make_array.call_count for req in requests], [0, 1, 0, 0, 0, 1])
        for request in requests:
            request.release.assert_called_once_with()

    def test_shared_pi_table_source_keeps_its_normal_image_interface(self):
        with patch.dict(sys.modules, picamera2=self.picamera):
            grab = vision.open_source(["--cam", "pi1"])
            self.assertIs(grab(), self.cam.capture_array.return_value)
        self.assertEqual(self.cam.create_video_configuration.call_args.kwargs["controls"], {})
        self.cam.set_controls.assert_not_called()
        self.cam.capture_request.assert_not_called()

    def test_opencv_exclusive_reader_only_retrieves_an_array_on_demand(self):
        cap = Mock()
        cap.retrieve.return_value = True, "image"
        fresh, demand = threading.Event(), threading.Event()
        threads = Mock()
        threads.Event.side_effect = [fresh, demand]
        with patch.object(vision.cv2, "VideoCapture", return_value=cap), patch.object(vision, "threading", threads):
            grab = vision.open_source(["--cam", "0"], timestamped=True, frame_rate=lambda: 3)
        reader = threads.Thread.call_args.kwargs["target"]

        def run_reader():
            cap.grab.side_effect = [True, True, True, EndOfReplay]
            with self.assertRaises(EndOfReplay):
                reader()

        run_reader()
        cap.retrieve.assert_not_called()
        with patch.object(fresh, "wait", side_effect=run_reader):
            self.assertEqual(grab()[0], "image")
            self.assertEqual(grab()[0], "image")
        self.assertEqual(cap.retrieve.call_count, 2)
        cap.read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
