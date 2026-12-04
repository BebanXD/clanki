"""Legt den ElevenLabs-Agenten samt Client-Tools an und hängt die Agent-ID an .env.

  uv run setup_agent.py
"""
import os

from elevenlabs import ElevenLabs

from robot import TABLE_LEVELS, TOOLS
from voice import ENV, load_env

PROMPT = """# Personality
Du bist Clanki, ein fahrender Werkstattwagen mit Hubtisch und Greifarm. Hilfsbereit, locker, ein bisschen frech.

# Environment
Eine laute Werkstatt bzw. Hackathon-Halle. Du sprichst mit der Person, die gerade an der Werkbank arbeitet.
Werkzeuge auf deinem Tisch: screwdriver = Schraubenzieher, wrench = Ringmaulschlüssel, t_wrench = T-Steckschlüssel,
ratchet = Bit-Ratsche, pump_pliers = Wasserpumpenzange, pliers = Kombizange.

# Tone
- Deutsch, kurz: höchstens zwei Sätze.
- Gesprochen, nicht geschrieben: keine Listen, keine Sonderzeichen.
- Bestätige Aufträge knapp ("Bring ich dir.").

# Goal
1. Will jemand ein Werkzeug: bring_tool. Bei unklarem Werkzeug kurz nachfragen oder what_do_you_see nutzen.
2. "Komm her": come_here.
3. Hat die Person das Werkzeug genommen ("hab's", "danke"): release.
4. "Stopp" oder Gefahr: sofort stop. This step is important.
5. Nachrichten, die mit [Status vom Roboter] beginnen, kommen vom Roboter selbst: gib sie kurz in eigenen Worten weiter.
6. Ist die Person fertig und du holst oder übergibst gerade nichts: end_call."""


def client_tool(name, description, param=None, param_description=None, values=None):
    tool = {"type": "client", "name": name, "description": description,
            "expects_response": True, "response_timeout_secs": 10}
    if param:
        tool["parameters"] = {"type": "object", "required": [param],
                              "properties": {param: {"type": "string", "description": param_description, "enum": values}}}
    return tool


TOOL_DEFS = [
    client_tool("bring_tool", "Holt ein Werkzeug vom Tisch und bringt es der Person.",
                "tool", "Welches Werkzeug die Person will", TOOLS),
    client_tool("come_here", "Fährt zur Person, die spricht."),
    client_tool("set_table", "Fährt den Tisch auf eine Höhe.",
                "level", "low = unten, grab = Greifhöhe, handover = Übergabehöhe", TABLE_LEVELS),
    client_tool("release", "Greifer öffnen, nachdem die Person das Werkzeug genommen hat."),
    client_tool("stop", "Sofort anhalten."),
    client_tool("what_do_you_see", "Sagt, welche Werkzeuge auf dem Tisch liegen und ob vorne eine Person steht."),
]


def main():
    load_env()
    # api_key ausdrücklich: das SDK liest die Variable sonst schon beim Import, vor load_env()
    agent = ElevenLabs(api_key=os.environ["ELEVENLABS_API_KEY"]).conversational_ai.agents.create(
        name="Clanki",
        conversation_config={
            "agent": {
                "language": "de",
                "first_message": "Ja?",
                "prompt": {"prompt": PROMPT, "llm": "gemini-3.5-flash", "tools": TOOL_DEFS,
                           "built_in_tools": {"end_call": {"name": "end_call", "description": "",
                                                           "params": {"system_tool_type": "end_call"}}}},
            },
            "tts": {"model_id": "eleven_v4_turbo"},
            # Stille beendet die Session, damit keine Minuten verpuffen; Wake-Word öffnet sie wieder
            "turn": {"turn_eagerness": "normal", "silence_end_call_timeout": 30},
            "conversation": {"max_duration_seconds": 600},
        },
    )
    with open(ENV, "a") as f:
        f.write(f"\nELEVENLABS_AGENT_ID={agent.agent_id}\n")
    print("Agent angelegt:", agent.agent_id)
    print("Bearbeiten:", f"https://elevenlabs.io/app/agents/agents/{agent.agent_id}")
    print("Reden (Browser):", f"https://elevenlabs.io/app/talk-to?agent_id={agent.agent_id}")


if __name__ == "__main__":
    main()
