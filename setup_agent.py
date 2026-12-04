"""Legt den ElevenLabs-Agenten samt Client-Tools an und schreibt die Agent-ID in .env.

  uv run --env-file .env setup_agent.py
"""
import os
import sys

import httpx

from robot import TABLE_LEVELS, TOOLS

API = "https://api.elevenlabs.io/v1/convai"
HEAD = {"xi-api-key": os.environ["ELEVENLABS_API_KEY"]}
ENV = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")

PROMPT = """Du bist Clanki, ein fahrender Werkstattwagen mit Hubtisch und Greifarm. Antworte kurz und locker auf Deutsch, höchstens zwei Sätze.
Werkzeuge: screwdriver = Schraubenzieher, wrench = Ringmaulschlüssel, t_wrench = T-Steckschlüssel, ratchet = Bit-Ratsche, pump_pliers = Wasserpumpenzange, pliers = Kombizange.
Wenn jemand ein Werkzeug will: bring_tool. "Komm her": come_here. Hat die Person das Werkzeug genommen ("hab's", "danke"): release.
"Stopp" oder Gefahr: sofort stop. Bei unklarem Werkzeug nachfragen oder what_do_you_see nutzen.
Nachrichten, die mit [Status vom Roboter] beginnen, kommen vom Roboter selbst: gib sie kurz in eigenen Worten weiter.
Beende das Gespräch nicht, solange du etwas holst oder übergibst. Sonst beende es mit end_call, wenn die Person fertig ist."""


def enum_param(name, desc, values):
    return {"type": "object", "required": [name],
            "properties": {name: {"type": "string", "description": desc, "enum": values}}}


TOOL_DEFS = [
    ("bring_tool", "Holt ein Werkzeug vom Tisch und bringt es der Person.",
     enum_param("tool", "Welches Werkzeug", TOOLS)),
    ("come_here", "Fährt zur Person, die spricht.", None),
    ("set_table", "Fährt den Tisch auf eine Höhe.", enum_param("level", "Höhe", TABLE_LEVELS)),
    ("release", "Greifer öffnen, nachdem die Person das Werkzeug genommen hat.", None),
    ("stop", "Sofort anhalten.", None),
    ("what_do_you_see", "Sagt, welche Werkzeuge auf dem Tisch liegen und ob eine Person vorne steht.", None),
]


def post(path, body):
    r = httpx.post(f"{API}/{path}", headers=HEAD, json=body, timeout=30)
    if r.status_code >= 400:
        sys.exit(f"{path}: {r.status_code} {r.text}")
    return r.json()


def main():
    ids = []
    for name, desc, params in TOOL_DEFS:
        cfg = {"type": "client", "name": name, "description": desc, "expects_response": True,
               "response_timeout_secs": 10}
        if params:
            cfg["parameters"] = params
        ids.append(post("tools", {"tool_config": cfg})["id"])
        print("Tool angelegt:", name)
    agent = post("agents/create", {
        "name": "Clanki",
        "conversation_config": {
            "agent": {
                "language": "de",
                "first_message": "Ja?",
                "prompt": {"prompt": PROMPT, "tool_ids": ids,
                           "built_in_tools": {"end_call": {"name": "end_call", "description": "",
                                                           "params": {"system_tool_type": "end_call"}}}},
            },
            "tts": {"model_id": "eleven_flash_v2_5"},  # Nicht-Englisch braucht ein v2.5-Modell
        },
    })
    agent_id = agent["agent_id"]
    with open(ENV, "a") as f:
        f.write(f"\nELEVENLABS_AGENT_ID={agent_id}\n")
    print("Agent angelegt:", agent_id, "-> .env")


if __name__ == "__main__":
    main()
