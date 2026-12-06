import json
import threading
import unittest
from copy import deepcopy
from html.parser import HTMLParser
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import Mock, patch

from elevenlabs import PromptAgentApiModelOutput

from brain import Brain
from real_robot import drive_page, serve
from robot import FakeRobot
from run import command
from setup_agent import FOLLOW_TOOL, follow_tool_update


class FollowCommands(unittest.TestCase):
    def test_drive_buttons_and_console(self):
        brain = Brain(FakeRobot())
        page = drive_page(brain.follow_settings)
        self.assertIn('data-cmd="come"', page)
        self.assertIn('data-cmd="follow"', page)
        for line, appearance in (("follow", "white_cap"), ("follow red_hair", "red_hair"),
                                 ("Folge mir", "red_hair"), ("follow person", "person"),
                                 ("follow", "person"), ("follow white_cap", "white_cap")):
            command(brain, line)
            brain.tick(.05)
            self.assertEqual(brain.state, "FOLLOW")
            self.assertEqual(brain.follow_settings["target"], appearance)
        command(brain, "follow pink_hat")
        self.assertTrue(brain.q.empty())

    def test_voice_setup_keeps_attached_tools_and_reuses_follow_tool(self):
        api = Mock()
        current = PromptAgentApiModelOutput(tools=[FOLLOW_TOOL]).tools[0]
        follow_tool = SimpleNamespace(id="follow-id", tool_config=current)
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
        api.tools.update.assert_not_called()

    def test_voice_setup_migrates_existing_follow_tool_and_preserves_other_tools(self):
        old = deepcopy(FOLLOW_TOOL)
        old["parameters"]["required"] = ["appearance"]
        old["parameters"]["properties"]["appearance"]["enum"] = ["red_hair", "white_cap"]
        stop = {"type": "client", "name": "stop", "description": "Sofort anhalten."}
        prompt = PromptAgentApiModelOutput(tools=[stop, old])
        updated = follow_tool_update(Mock(), prompt)
        self.assertEqual([tool["name"] for tool in updated["tools"]], ["stop", FOLLOW_TOOL["name"]])
        self.assertEqual(updated["tools"][1], FOLLOW_TOOL)
        self.assertEqual(follow_tool_update(Mock(), PromptAgentApiModelOutput(**updated)), {})
        self.assertEqual(FOLLOW_TOOL["parameters"]["required"], [])
        self.assertEqual(set(FOLLOW_TOOL["parameters"]["properties"]["appearance"]["enum"]),
                         {"person", "white_cap", "red_hair"})

        api = Mock()
        attached = SimpleNamespace(id="follow-id", tool_config=prompt.tools[1])
        api.tools.list.return_value = SimpleNamespace(tools=[attached], next_cursor=None)
        ids = SimpleNamespace(tools=None, tool_ids=["stop-id", "follow-id"])
        self.assertEqual(follow_tool_update(api, ids), {})
        api.tools.create.assert_not_called()
        api.tools.update.assert_called_once()
        args, kwargs = api.tools.update.call_args
        self.assertEqual(args, ("follow-id",))
        updated_config = kwargs["request"].tool_config
        self.assertFalse(updated_config.parameters.required)
        self.assertIn("person", updated_config.parameters.properties["appearance"].enum)


class DrivePageControls(HTMLParser):
    def __init__(self):
        super().__init__()
        self.sliders = {}
        self.steps = {}
        self.target_options = {}
        self.select = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "input" and attrs.get("type") == "range":
            self.sliders[attrs["id"]] = tuple(float(attrs[a]) for a in ("min", "max", "value"))
            self.steps[attrs["id"]] = float(attrs["step"])
        if tag == "select":
            self.select = attrs.get("id")
        if tag == "option" and self.select == "target":
            self.target_options[attrs["value"]] = "selected" in attrs

    def handle_endtag(self, tag):
        if tag == "select":
            self.select = None


class DriveSettingsHTTPTest(unittest.TestCase):
    def setUp(self):
        self.robot = FakeRobot()
        self.brain = Brain(self.robot)
        self.abort = Mock()
        # Den echten Handler auf Loopback testen. Die Kamera-Threads bleiben aus.
        with (patch.object(ThreadingHTTPServer, "__init__", autospec=True, return_value=None) as create,
              patch("real_robot.threading.Thread")):
            serve(self.robot, 0, brain=self.brain, abort=self.abort)
        handler = create.call_args.args[2]
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        worker = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": .01})
        worker.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(self.server.shutdown)

    def request(self, method, path, body=None):
        conn = HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        try:
            conn.request(method, path, json.dumps(body) if body is not None else None,
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()

    def test_settings_api_validates_and_updates_the_live_drive_page(self):
        status, raw = self.request("GET", "/follow-settings")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw), {"speed": .15, "detection_fps": 3, "search_angle": 180, "stop_distance": 1.5,
                                           "distance_tolerance": .20, "target": "white_cap"})
        settings = {"speed": .25, "detection_fps": 6, "search_angle": 30, "stop_distance": 2.2,
                    "distance_tolerance": .35, "target": "person"}
        status, raw = self.request("POST", "/follow-settings", settings)
        self.assertEqual((status, json.loads(raw)), (200, settings))
        self.assertEqual(self.brain.follow_settings, settings)
        self.assertEqual(self.robot.detection_fps, 6)
        self.assertEqual(self.request("POST", "/follow-settings", {"detection_fps": 2.5})[0], 400)
        self.assertEqual(self.request("POST", "/follow-settings", {"distance_tolerance": .55})[0], 400)
        self.assertEqual(self.request("POST", "/follow-settings", {"speed": .05, "search_angle": 181})[0], 400)
        self.assertEqual(self.brain.follow_settings, settings)
        self.abort.assert_not_called()
        self.assertEqual((self.robot.v, self.robot.w), (0, 0))

        status, raw = self.request("GET", "/drive")
        self.assertEqual(status, 200)
        form = DrivePageControls()
        form.feed(raw.decode())
        self.assertIn("Erkennungsrate", raw.decode())
        self.assertIn("Abstandstoleranz ±", raw.decode())
        self.assertIn('for="stop_distance distance_tolerance"', raw.decode())
        self.assertEqual(list(form.sliders), ["speed", "detection_fps", "search_angle", "stop_distance",
                                              "distance_tolerance"])
        self.assertEqual(form.sliders["detection_fps"], (2, 8, 6))
        self.assertEqual(form.steps["detection_fps"], 1)
        self.assertEqual(form.sliders["speed"], (.05, .30, .25))
        self.assertEqual(form.sliders["search_angle"], (0, 180, 30))
        self.assertEqual(form.sliders["stop_distance"], (.6, 3.0, 2.2))
        self.assertEqual(form.sliders["distance_tolerance"], (.05, .50, .35))
        self.assertEqual(form.steps["distance_tolerance"], .05)
        self.assertEqual(form.target_options, {"white_cap": False, "person": True, "red_hair": False})

    def test_manual_pad_uses_updated_speed_and_accepts_existing_velocity_commands(self):
        self.assertEqual(self.request("POST", "/drive?forward=1&turn=0")[0], 204)
        self.assertAlmostEqual(self.robot.v, .15)
        self.assertEqual(self.request("POST", "/follow-settings", {"speed": .05})[0], 200)
        self.assertEqual(self.request("POST", "/drive?forward=1&turn=0")[0], 204)
        self.assertAlmostEqual(self.robot.v, .05)
        self.assertEqual(self.request("POST", "/drive?v=0.1&w=-0.2")[0], 204)
        self.assertEqual((self.robot.v, self.robot.w), (.1, -.2))


if __name__ == "__main__":
    unittest.main()
