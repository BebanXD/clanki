import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from elevenlabs import PromptAgentApiModelOutput

from brain import Brain
from real_robot import drive_page
from robot import FakeRobot
from run import command
from setup_agent import FOLLOW_TOOL, follow_tool_update


class FollowCommands(unittest.TestCase):
    def test_drive_buttons_and_console(self):
        page = drive_page()
        brain = Brain(FakeRobot())
        self.assertIn('data-cmd="follow"', page)
        self.assertIn('data-cmd="follow red_hair"', page)
        for line, appearance in (("follow", "white_cap"), ("Folge mir", "white_cap"),
                                 ("follow red_hair", "red_hair"), ("follow white_cap", "white_cap")):
            command(brain, line)
            self.assertEqual(brain.q.get_nowait(), ("follow", appearance))
        command(brain, "follow pink_hat")
        self.assertTrue(brain.q.empty())

    def test_voice_setup_keeps_attached_tools_and_reuses_follow_tool(self):
        api = Mock()
        name = FOLLOW_TOOL["name"]
        follow_tool = SimpleNamespace(id="follow-id", tool_config=SimpleNamespace(name=name))
        api.tools.list.return_value = SimpleNamespace(tools=[], next_cursor=None)
        api.tools.create.return_value = follow_tool
        prompt = SimpleNamespace(tools=None, tool_ids=["stop-id"])
        expected = {"tool_ids": ["stop-id", "follow-id"]}
        self.assertEqual(follow_tool_update(api, prompt), expected)
        api.tools.create.assert_called_once()

        # Erneuter Aufruf nach fehlgeschlagenem agents.update() findet das schon angelegte Tool.
        api.tools.list.return_value.tools = [follow_tool]
        self.assertEqual(follow_tool_update(api, prompt), expected)
        prompt.tool_ids = expected["tool_ids"]
        self.assertEqual(follow_tool_update(api, prompt), {})
        api.tools.create.assert_called_once()

    def test_voice_setup_preserves_legacy_inline_tool(self):
        stop = {"type": "client", "name": "stop", "description": "Sofort anhalten."}
        prompt = PromptAgentApiModelOutput(tools=[stop])
        updated = follow_tool_update(Mock(), prompt)
        self.assertEqual([tool["name"] for tool in updated["tools"]], ["stop", FOLLOW_TOOL["name"]])
        self.assertEqual(follow_tool_update(Mock(), PromptAgentApiModelOutput(**updated)), {})


if __name__ == "__main__":
    unittest.main()
