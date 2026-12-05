import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from brain import Brain
from robot import FakeRobot
from run import command
from voice import Voice


class ArmLightCommandTests(unittest.TestCase):
    def setUp(self):
        self.robot = FakeRobot()
        self.brain = Brain(self.robot)
        self.voice_light = Voice._tools(SimpleNamespace(brain=self.brain)).tools["set_arm_light"][0]

    def test_cli_and_voice_switch_light_during_handover(self):
        self.brain.state = "HANDOVER"
        self.robot.arm, self.robot.holding = "handover", "pliers"
        self.brain.q.put(("release", None))
        self.assertEqual(self.robot.arm_light_state(), {"available": True, "enabled": None})
        self.assertIn("Einschaltbefehl", command(self.brain, "light on"))
        self.assertIs(self.robot.arm_light_state()["enabled"], True)
        self.assertIn("Ausschaltbefehl", self.voice_light({"enabled": False}))
        self.assertIs(self.robot.arm_light_state()["enabled"], False)
        self.assertEqual((self.brain.state, self.robot.arm, self.robot.holding), ("HANDOVER", "handover", "pliers"))
        self.assertEqual(list(self.brain.q.queue), [("release", None)])

    def test_invalid_cli_and_voice_inputs_leave_lamp_in_current_state(self):
        self.assertIsNone(self.robot.set_arm_light(True))
        for line in ("light", "light false", "light on off", "light 1"):
            self.assertEqual(command(self.brain, line), "Aufruf: light on|off")
        for value in (None, "false", 0, 1):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.robot.set_arm_light(value)
                self.assertIn("nicht geschaltet", self.voice_light({"enabled": value}))
        self.assertIn("nicht geschaltet", self.voice_light({}))
        self.assertIs(self.robot.arm_light_state()["enabled"], True)

    def test_connection_errors_reach_console_and_voice(self):
        self.robot.set_arm_light = Mock(side_effect=[RuntimeError("Arm getrennt"), OSError("Port belegt")])
        self.assertIn("Arm getrennt", command(self.brain, "light off"))
        self.assertIn("Port belegt", self.voice_light({"enabled": True}))
        self.assertIsNone(self.robot.arm_light_state()["enabled"])
        self.assertTrue(self.brain.q.empty())


if __name__ == "__main__":
    unittest.main()
