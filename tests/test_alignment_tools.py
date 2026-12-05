import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from elevenlabs.types import ClientToolConfigInput, ClientToolConfigOutput

from setup_agent import TOOL_DEFS, agent_tool_settings


class AgentToolSettingsTests(unittest.TestCase):
    def test_existing_agent_keeps_unrelated_ids_and_reuses_current_definitions(self):
        api = Mock()
        definitions = {d["name"]: d for d in TOOL_DEFS}
        configs = {
            "unrelated": SimpleNamespace(name="custom"),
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
        old_light = Mock()
        old_light.model_dump.return_value = {"name": "set_arm_light", "type": "client"}
        definitions = agent_tool_settings(None, SimpleNamespace(tool_ids=[], tools=[custom, old_light]))["tools"]
        self.assertEqual([d["name"] for d in definitions], ["custom", "bring_tool", "check_tool", "align_all", "set_arm_light"])
        for d in definitions[1:4]:
            self.assertIn("tolerance_deg", d["parameters"]["properties"])
            self.assertNotIn("tolerance_deg", d["parameters"]["required"])
        self.assertEqual(definitions[-1], next(d for d in TOOL_DEFS if d["name"] == "set_arm_light"))

    def test_new_and_existing_light_tool_requires_boolean_and_upgrades_stale_ids(self):
        light = next(d for d in TOOL_DEFS if d["name"] == "set_arm_light")
        params = ClientToolConfigInput.model_validate(light).parameters
        self.assertEqual(params.required, ["enabled"])
        self.assertEqual(params.properties["enabled"].type, "boolean")
        for kind, required, expected in (("string", ["enabled"], "new-set_arm_light"),
                                          ("boolean", [], "new-set_arm_light"),
                                          ("boolean", ["enabled"], "saved-light")):
            with self.subTest(kind=kind, required=required):
                schema = {"type": "object", "properties": {"enabled": {"type": kind}}, "required": required}
                saved = ClientToolConfigOutput.model_validate({**light, "parameters": schema})
                api = Mock()
                api.tools.get.return_value = SimpleNamespace(tool_config=saved)
                api.tools.create.side_effect = lambda request: SimpleNamespace(id="new-" + request["tool_config"]["name"])
                ids = agent_tool_settings(api, SimpleNamespace(tool_ids=["saved-light"]))["tool_ids"]
                self.assertEqual(ids, [expected, "new-bring_tool", "new-check_tool", "new-align_all"])


if __name__ == "__main__":
    unittest.main()
