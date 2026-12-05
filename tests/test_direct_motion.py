import math
import threading
import unittest
from unittest.mock import call, patch

from brain import Brain
from robot import FakeRobot


class DirectMotionTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.robot = FakeRobot(clock=lambda: self.now)
        self.messages = []
        self.brain = Brain(self.robot, say=self.messages.append, clock=lambda: self.now)

    def tick(self):
        self.now += .05
        self.brain.tick(.05)
        self.robot.step(.05)

    def finish(self, face):
        self.tick()
        self.assertEqual(self.brain.face, face)
        for _ in range(400):
            self.tick()
            if self.brain.state == "IDLE":
                break
        self.assertEqual((self.brain.state, self.robot.v, self.robot.w), ("IDLE", 0, 0))

    def test_turn_and_move_stop_at_requested_angle_and_distance(self):
        for direction, degrees in (("left", 90), ("right", 180)):
            self.brain.turn(direction, degrees)
            self.finish("turn_" + direction)
        self.assertAlmostEqual(self.robot.th, -math.pi / 2)
        for direction, face, expected_y in (("forward", "forward", .75), ("backward", "reverse", 1.0)):
            self.brain.move(direction)
            self.finish(face)
            self.assertAlmostEqual(self.robot.y, expected_y)

    def test_stop_discards_queued_motion_and_cannot_resume_after_slow_scan(self):
        self.brain.turn("left")
        self.brain.stop()
        with patch.object(self.robot, "drive", wraps=self.robot.drive) as send:
            self.tick()
            self.assertTrue(all(call.args == (0, 0) for call in send.call_args_list))
        self.brain.move("forward")
        scan = self.robot.scan()
        def stop_during_scan():
            self.brain.stop()
            return scan
        with patch.object(self.robot, "scan", side_effect=stop_during_scan):
            self.tick()
        self.assertEqual((self.robot.v, self.robot.w, self.robot.x), (0, 0, 1))
        self.tick()
        self.assertEqual(self.brain.state, "IDLE")

    def test_reverse_checks_rear_clearance_and_stale_scan_blocks_turn(self):
        self.robot.obstacles = [(self.robot.x - .45, self.robot.y, .1)]
        self.brain.move("backward")
        self.tick()
        self.assertEqual((self.robot.x, self.brain.state), (1, "IDLE"))
        with patch.object(self.robot, "scan", return_value=[]):
            self.brain.turn("right")
            self.tick()
        self.assertEqual(self.robot.th, 0)
        self.assertIn("nicht frei", self.messages[-1])

    def test_vision_off_allows_only_direct_motion_with_verified_clearance(self):
        self.robot.vision_mode = "off"
        unverified = [(angle, 0.0) for angle, _ in self.robot.scan()]

        def vision_drive(v, w):
            self.assertEqual((v, w), (0, 0))
            self.robot.drive(v, w)
            return v, w

        with patch.object(self.robot, "vision_drive", side_effect=vision_drive, create=True):
            with patch.object(self.robot, "measured_scan", return_value=unverified):
                for command in (lambda: self.brain.move("forward"),
                                lambda: self.brain.move("backward"),
                                lambda: self.brain.turn("left")):
                    command()
                    self.tick()
                    self.assertEqual((self.brain.state, self.robot.v, self.robot.w), ("IDLE", 0, 0))
                    self.assertIn("nicht frei", self.messages[-1])
            self.brain.move("forward")
            self.tick()
            self.assertEqual(self.brain.state, "DIRECT")
            self.assertGreater(self.robot.v, 0)
            self.brain.stop()
            self.assertEqual(self.robot.v, 0)

    def test_manual_drive_supersedes_queued_voice_motion_without_a_cleanup_stop(self):
        self.brain.turn("left")
        with patch.object(self.robot, "drive", wraps=self.robot.drive) as send:
            self.brain.drive_manually(.20, 0)
            self.tick()
            self.assertEqual(send.call_args_list, [call(.20, 0)])
        self.assertEqual((self.brain.state, self.robot.v, self.robot.w), ("IDLE", .20, 0))
        self.assertIn("aktiv", self.brain.turn("left"))

    def test_manual_drive_takes_over_while_voice_checks_clearance(self):
        scan = self.robot.measured_scan()

        def during_scan():
            self.brain.drive_manually(.20, .10)
            return scan

        with patch.object(self.robot, "drive", wraps=self.robot.drive) as send:
            self.brain.move("forward")
            with patch.object(self.robot, "measured_scan", side_effect=during_scan):
                self.tick()
            self.tick()
            self.assertEqual(send.call_args_list, [call(.20, .10)])
        self.assertEqual((self.brain.state, self.robot.v, self.robot.w), ("IDLE", .20, .10))

    def test_arm_fault_brakes_pending_manual_drive(self):
        self.brain.turn("left")
        self.brain.drive_manually(.20, 0)
        self.robot.arm_error = "Armfehler"
        self.tick()
        self.assertEqual((self.brain.state, self.robot.v, self.robot.w), ("IDLE", 0, 0))

    def test_hard_stop_supersedes_pending_manual_drive(self):
        self.brain.turn("left")
        self.brain.drive_manually(.20, 0)
        self.brain.stop()
        with patch.object(self.robot, "drive", wraps=self.robot.drive) as send:
            self.brain.drive_manually(.25, 0)  # eine vom Browser bereits gesendete Wiederholung
            self.tick()
            self.assertEqual(send.call_args_list, [call(0, 0)])
        self.assertEqual((self.brain.state, self.robot.v, self.robot.w), ("IDLE", 0, 0))

    def test_limits_and_absent_base_reject_without_moving(self):
        for value in (True, 0, -1, math.nan, math.inf, 361):
            self.brain.turn("left", value)
        for value in (False, None, "haha", 1.1):
            self.brain.move("forward", value)
        self.brain.turn("up")
        self.brain.move("left")
        self.robot.drive_available = False
        self.assertIn("Keine Fahrbasis", self.brain.turn("right"))
        self.assertTrue(self.brain.q.empty())

    def test_slow_camera_cannot_queue_pre_stop_bring_after_stop_is_consumed(self):
        inspecting, resume = threading.Event(), threading.Event()
        response = []

        def delayed(*args, **kwargs):
            inspecting.set()
            if not resume.wait(2):
                raise TimeoutError("Testkamera wartet zu lange")
            return {"ratchet": (.2, .1)}

        with patch.object(self.robot, "tools", side_effect=delayed):
            worker = threading.Thread(target=lambda: response.append(self.brain.bring("ratchet")))
            worker.start()
            try:
                self.assertTrue(inspecting.wait(2))
                self.brain.stop()
                self.tick()
            finally:
                resume.set()
                worker.join(2)
        self.assertIn("durch Stopp verworfen", response[0])
        self.assertTrue(self.brain.q.empty())
        self.assertEqual(self.brain.state, "IDLE")

    def test_expired_scan_cannot_start_a_late_direct_movement(self):
        scan = self.robot.scan()

        def late():
            self.now += 3
            return scan

        self.brain.move("forward", .1)
        with patch.object(self.robot, "scan", side_effect=late):
            self.tick()
        self.assertEqual((self.brain.state, self.robot.v, self.robot.w), ("IDLE", 0, 0))

    def test_fistbump_attempt_shows_expression_without_claiming_contact(self):
        with patch.object(self.robot, "offer_fistbump", side_effect=ValueError("Keine aktuelle Hand im Bild.")):
            self.brain.fistbump()
            self.tick()
        self.assertEqual(self.brain.state, "IDLE")
        self.assertEqual(self.brain.face, "fistbump")
        self.assertIn("Keine aktuelle Hand", self.messages[-1])
        self.brain.stop()
        self.assertEqual(self.brain.face, "stopped")

    def test_fistbump_rejected_before_attempt_leaves_current_face(self):
        self.brain.move("forward")
        self.tick()
        self.brain.fistbump()
        self.tick()
        self.assertEqual(self.brain.face, "forward")

    def test_light_can_switch_during_motion_without_preempting_the_drive(self):
        self.brain.turn("left", 30)
        self.tick()
        self.assertIn("Einschaltbefehl", self.brain.set_light(True))
        self.assertEqual(self.brain.face, "turn_left")
        self.assertIn("Ausschaltbefehl", self.brain.set_light(False))
        self.brain.stop()
        self.assertEqual((self.robot.v, self.robot.w), (0, 0))
