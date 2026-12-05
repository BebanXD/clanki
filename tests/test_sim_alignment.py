import math
import unittest

from alignment import axis_error, plan_nudge
from robot import FakeRobot, SIM_NUDGE_SECONDS


class SimAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.robot = FakeRobot(clock=lambda: self.now)

    def start_ratchet_stroke(self):
        pose = self.robot.tool_poses()["ratchet"]
        self.assertAlmostEqual(abs(axis_error(pose)), math.pi / 2)
        nudge = plan_nudge(pose)
        self.assertIsNotNone(nudge)
        self.assertTrue(self.robot.arm_nudge("ratchet", nudge))
        return nudge

    def advance(self, seconds):
        self.now += seconds
        self.robot.step(seconds)

    def assert_pose(self, expected):
        actual = self.robot.tool_poses()["ratchet"]
        self.assertAlmostEqual(actual.x, expected.x)
        self.assertAlmostEqual(actual.y, expected.y)
        self.assertAlmostEqual(math.sin(actual.angle - expected.angle), 0.0)
        self.assertEqual(self.robot.tools()["ratchet"], (actual.x, actual.y))

    def test_partial_and_complete_stroke_leave_tool_on_table(self):
        nudge = self.start_ratchet_stroke()
        self.advance(SIM_NUDGE_SECONDS / 2)
        self.assertTrue(self.robot.busy())
        self.assert_pose(nudge.pose_at(0.5))
        self.advance(SIM_NUDGE_SECONDS / 2)
        self.assertFalse(self.robot.busy())
        self.assert_pose(nudge.pose_at(1.0))
        self.assertIsNone(self.robot.holding)

    def test_stop_freezes_the_measured_pose_partway_through_a_stroke(self):
        nudge = self.start_ratchet_stroke()
        self.now += SIM_NUDGE_SECONDS / 4
        self.robot.cancel_nudge()
        self.advance(2 * SIM_NUDGE_SECONDS)
        self.assertFalse(self.robot.busy())
        self.assert_pose(nudge.pose_at(0.25))

    def test_camera_does_not_invent_alignment_or_move_the_observed_tool(self):
        pose = self.robot.tool_poses()["ratchet"]
        centers = {"ratchet": (pose.x, pose.y), "pliers": (0.18, 0.10)}
        self.robot.observe_table(centers, {"ratchet": pose})
        self.assertEqual(self.robot.tools(), centers)
        self.assertEqual(self.robot.tool_poses(), {"ratchet": pose})
        self.assertFalse(self.robot.arm_nudge("ratchet", plan_nudge(pose)))
        self.robot.rotate_tool("ratchet", math.pi / 6)
        self.assertEqual(self.robot.tool_poses()["ratchet"], pose)


if __name__ == "__main__":
    unittest.main()
