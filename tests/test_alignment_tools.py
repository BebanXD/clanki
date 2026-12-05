import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from setup_agent import TOOL_DEFS, agent_tool_settings


class AgentToolSettingsTests(unittest.TestCase):
    def test_existing_agent_keeps_unrelated_ids_and_reuses_current_definitions(self):
        api = Mock()
        definitions = {d["name"]: d for d in TOOL_DEFS}
        configs = {
            "unrelated": SimpleNamespace(name="custom"),
            "old-table": SimpleNamespace(name="set_table"),
            "old-bring": SimpleNamespace(name="bring_tool", parameters=SimpleNamespace(properties={})),
            "existing-check": SimpleNamespace(name="check_tool", parameters=SimpleNamespace(properties={"tolerance_deg": {}})),
        }
        api.tools.get.side_effect = lambda tool_id: SimpleNamespace(tool_config=configs[tool_id])
        api.tools.create.side_effect = lambda request: SimpleNamespace(id="new-" + request["tool_config"]["name"])
        prompt = SimpleNamespace(tool_ids=list(configs))
        self.assertEqual(agent_tool_settings(api, prompt)["tool_ids"],
                         ["unrelated", "new-bring_tool", "existing-check", "new-align_all", "new-set_arm_light"])
        self.assertEqual([call.kwargs["request"]["tool_config"] for call in api.tools.create.call_args_list],
                         [definitions["bring_tool"], definitions["align_all"], definitions["set_arm_light"]])

    def test_inline_agent_preserves_its_other_tools(self):
        custom = Mock()
        custom.model_dump.return_value = {"name": "custom", "type": "client"}
        old_table = Mock()
        old_table.model_dump.return_value = {"name": "set_table", "type": "client"}
        definitions = agent_tool_settings(None, SimpleNamespace(tool_ids=[], tools=[custom, old_table]))["tools"]
        self.assertEqual([d["name"] for d in definitions],
                         ["custom", "bring_tool", "check_tool", "align_all", "set_arm_light"])
        lamp = definitions[-1]["parameters"]
        self.assertEqual(lamp["properties"]["enabled"]["type"], "boolean")
        self.assertEqual(lamp["required"], ["enabled"])
        for d in definitions[1:-1]:
            self.assertIn("tolerance_deg", d["parameters"]["properties"])
            self.assertNotIn("tolerance_deg", d["parameters"]["required"])


if __name__ == "__main__":
    unittest.main()
