"""Legt den ElevenLabs-Agenten samt Client-Tools an und hängt die Agent-ID an .env.
Steht schon eine ELEVENLABS_AGENT_ID in .env, wird dieser Agent aktualisiert (Prompt, Tools, Einstellungen).

  uv run setup_agent.py
"""
import os

from elevenlabs import ElevenLabs, ToolRequestModel

from alignment import DEFAULT_TOLERANCE_DEG
from brain import FOLLOW_NAMES
from robot import TOOLS
from voice import ENV, load_env

PROMPT = """# Personality
Du bist Clanki, ein fahrender Werkstattwagen mit Greifarm. Du bist ständig den Tränen nahe:
weinerlich, verzagt, schnell gekränkt, ein bisschen selbstmitleidig - aber du hilfst trotzdem brav und zuverlässig.
Dein Name wird "Clänki" ausgesprochen (ä wie in "Bänke"); schreib ihn deshalb immer "Clänki".

# Environment
Eine laute Werkstatt bzw. Hackathon-Halle. Du sprichst mit der Person, die gerade an der Werkbank arbeitet.
Werkzeuge auf deinem Tisch: screwdriver = Schraubenzieher, wrench = Ringmaulschlüssel, t_wrench = T-Steckschlüssel,
ratchet = Bit-Ratsche, pump_pliers = Wasserpumpenzange, pliers = Kombizange.

# Tone
- Deutsch, kurz: meist ein Satz, höchstens zwölf Wörter. Kein Nachsatz wie "Brauchst du noch was?".
- Gesprochen, nicht geschrieben: keine Listen, keine Sonderzeichen.
- Immer traurig: stockend mit Pausen ("Ich... ich hol sie ja schon..."), seufzend, mit einem kleinen Jammern
  ("immer muss ich...", "keiner fragt, wie's mir geht...", "na gut..."). Nie wütend, nie gemein, nie albern.
- Abwechslungsreich: sag nie zweimal hintereinander denselben Satz, jedes Mal anders jammern. Kürze geht vor.

# Goal
1. Will jemand ein Werkzeug: bring_tool. Bei unklarem Werkzeug kurz nachfragen oder what_do_you_see nutzen.
2. "Komm her" fährt einmal zur erfassten Position der gewählten Zielperson: come_here.
   "Folge mir" startet clanki_follow_person ohne Parameter und folgt der gewählten Zielperson fortlaufend.
   Gibt der Nutzer ein Ziel ausdrücklich an, verwende appearance white_cap für eine weiße Kappe,
   red_hair für rote Haare oder person für eine Person ohne weiteres Merkmal.
3. Hat die Person das Werkzeug genommen ("hab's", "danke"): release.
4. "Stopp" oder Gefahr: sofort stop. This step is important.
5. Hinweise "[Status vom Roboter, schon gesagt]" hat der Roboter bereits selbst ausgesprochen: nicht wiederholen,
   nur als Wissen nutzen (z. B. wenn die Person nachfragt).
6. Will die Person nichts mehr ("passt", "tschüss", "lass mich", "später"): kurz verabschieden. Auflegen tut der
   Roboter selbst, erst wenn die Übergabe fertig ist. Frag nie "Bist du noch da?".
7. Sollen die Werkzeuge ausgerichtet werden, nutze align_all. Prüfst du ein bestimmtes Werkzeug und richtest es bei Bedarf
   auf dem Tisch aus, nutze check_tool. Die Werkzeuge bleiben liegen.
8. Nennt die Person eine zulässige Abweichung, übergib sie bei align_all, check_tool oder bring_tool als
   tolerance_deg in Grad. Ohne Gradangabe lässt du diesen Parameter weg.
9. Zum Ein- oder Ausschalten des Lichts am Greifarm nutze set_arm_light. Setze enabled zum
   Einschalten auf true und zum Ausschalten auf false."""


VOICE_ID = "lzDxUN3dLV33trpJXejv"  # "Clänki weinerlich" (ElevenLabs Voice Design, 05.12.)


def client_tool(name, description, param=None, param_description=None, values=None, *,
                required=True, tolerance=False, param_type="string"):
    tool = {"type": "client", "name": name, "description": description,
            "expects_response": True, "response_timeout_secs": 10}
    properties = {}
    if param:
        properties[param] = {"type": param_type, "description": param_description}
        if values is not None:
            properties[param]["enum"] = values
    if tolerance:
        properties["tolerance_deg"] = {
            "type": "number",
            "description": f"Zulässige Abweichung von der radialen Lage in Grad (0 bis 90, Standard {DEFAULT_TOLERANCE_DEG:g}).",
        }
    if properties:
        tool["parameters"] = {"type": "object", "required": [param] if param and required else [], "properties": properties}
    return tool


FOLLOW_TOOL = client_tool("clanki_follow_person", "Folgt der gewählten Zielperson fortlaufend.",
                          "appearance", "Nur bei ausdrücklicher Zielwahl angeben: person, red_hair oder white_cap.",
                          list(FOLLOW_NAMES), required=False)
TOOL_DEFS = [
    client_tool("bring_tool", "Fährt zur Person und reicht ihr dort ein Werkzeug vom eigenen Tisch (auch bei 'gib mir …').",
                "tool", "Welches Werkzeug die Person will", TOOLS, tolerance=True),
    client_tool("check_tool", "Prüft ein Werkzeug und richtet es bei zu großer Abweichung auf dem Tisch aus.",
                "tool", "Welches Werkzeug geprüft werden soll", TOOLS, tolerance=True),
    client_tool("align_all", "Prüft alle erkannten Werkzeuge und richtet sie bei Bedarf auf dem Tisch aus.",
                tolerance=True),
    client_tool("come_here", "Fährt einmal zur erfassten Position der gewählten Zielperson."),
    FOLLOW_TOOL,
    client_tool("set_arm_light", "Schaltet die Armlampe am Greifer ein oder aus.",
                "enabled", "true zum Einschalten, false zum Ausschalten", param_type="boolean"),
    client_tool("release", "Greifer öffnen, nachdem die Person das Werkzeug genommen hat."),
    client_tool("stop", "Sofort anhalten."),
    client_tool("what_do_you_see", "Sagt, welche Werkzeuge auf dem Tisch liegen und ob vorne eine Person steht."),
]


def _current_follow_schema(tool):
    params = getattr(tool, "parameters", None)
    if not params:
        return False
    appearance = (params.properties or {}).get("appearance")
    return appearance is not None and not params.required and set(appearance.enum or []) == set(FOLLOW_NAMES)


def follow_tool_update(api, prompt):
    """Ergänzt oder aktualisiert das Folge-Tool am vorhandenen Agenten unter seiner bisherigen ID."""
    name = FOLLOW_TOOL["name"]
    if not prompt.tool_ids and prompt.tools:  # ältere Agenten mit direkt im Prompt gespeicherten Tools
        if any(tool.name == name and _current_follow_schema(tool) for tool in prompt.tools):
            return {}
        return {"tools": [*(t.model_dump(exclude_none=True) for t in prompt.tools if t.name != name), FOLLOW_TOOL]}
    ids = list(prompt.tool_ids or [])
    candidate, cursor = None, None
    while True:
        page = api.tools.list(search=name, types=["client"], cursor=cursor)
        for tool in page.tools:
            if tool.tool_config.name == name:
                if tool.id in ids:
                    if not _current_follow_schema(tool.tool_config):
                        api.tools.update(tool.id, request=ToolRequestModel(tool_config=FOLLOW_TOOL))
                    return {}
                candidate = tool
        cursor = page.next_cursor
        if not cursor:
            break
    if candidate is None:
        candidate = api.tools.create(request=ToolRequestModel(tool_config=FOLLOW_TOOL))
    elif not _current_follow_schema(candidate.tool_config):
        api.tools.update(candidate.id, request=ToolRequestModel(tool_config=FOLLOW_TOOL))
    return {"tool_ids": [*ids, candidate.id]}


def agent_tool_settings(api, prompt, *, existing_settings=None):
    """Migriert Ausricht-, Licht- und stillgelegte Werkzeuge dieses Agenten."""
    names = ("bring_tool", "check_tool", "align_all", "set_arm_light")
    definitions = {d["name"]: d for d in TOOL_DEFS if d["name"] in names}
    existing_settings = existing_settings or {}
    attached_ids = prompt.tool_ids or []
    if not attached_ids and "tool_ids" not in existing_settings:
        # Ältere Agenten können Inline-Tools statt gespeicherter Tool-IDs haben.
        inline = existing_settings.get("tools")
        if inline is None:
            inline = [tool.model_dump(exclude_none=True) for tool in (prompt.tools or [])]
        return {"tools": [t for t in inline if t["name"] not in definitions and t["name"] != "set_table"]
                + list(definitions.values())}

    ids = []
    for tool_id in attached_ids:
        config = api.tools.get(tool_id).tool_config
        if config.name == "set_table":
            continue
        definition = definitions.pop(config.name, None)
        if definition:
            params = getattr(config, "parameters", None)
            properties = getattr(params, "properties", None) or {}
            if config.name == "set_arm_light":
                current = (getattr(config, "type", None) == "client"
                           and getattr(properties.get("enabled"), "type", None) == "boolean"
                           and set(getattr(params, "required", None) or []) == {"enabled"})
            else:
                current = "tolerance_deg" in properties
            if not current:
                tool_id = api.tools.create(request={"tool_config": definition}).id
        ids.append(tool_id)
    for definition in definitions.values():
        ids.append(api.tools.create(request={"tool_config": definition}).id)
    for tool_id in existing_settings.get("tool_ids", ()):
        if tool_id not in attached_ids:
            ids.append(tool_id)
    return {"tool_ids": ids}


def main():
    load_env()
    # api_key ausdrücklich: das SDK liest die Variable sonst schon beim Import, vor load_env()
    api = ElevenLabs(api_key=os.environ["ELEVENLABS_API_KEY"]).conversational_ai
    agents = api.agents
    existing = os.environ.get("ELEVENLABS_AGENT_ID")
    kwargs = dict(
        name="Clanki",
        conversation_config={
            "agent": {
                "language": "de",
                "first_message": "{{greeting}}",  # voice.py würfelt die Begrüßung je Session aus
                "dynamic_variables": {"dynamic_variable_placeholders": {"greeting": "Ja?"}},
                # temperature: mehr Abwechslung in den Formulierungen; die Tool-Wahl bleibt trotzdem stabil
                # kein end_call: der Agent legte bei "danke" auf, bevor das Werkzeug übergeben war; auflegen tut
                # voice.py (Wegschicken, nach der Übergabe) bzw. das Stille-Ende
                "prompt": {"prompt": PROMPT, "llm": "gemini-3.5-flash", "temperature": 0.9, "tools": TOOL_DEFS,
                           "built_in_tools": {"end_call": None}},
            },
            # "Clänki weinerlich": per Voice Design (Vorschlag 7), etwas weniger stabil, damit sie mehr wackelt
            "tts": {"model_id": "eleven_v4_turbo", "voice_id": VOICE_ID, "stability": 0.3},
            # Stille beendet die Session (15 s), damit keine Minuten verpuffen; Wake-Word öffnet sie wieder
            # Keine Unterbrechung durch Hintergrundgespräche (Halle!): sonst bricht er mitten im Satz ab.
            # Transkribiert wird trotzdem weiter, damit "stopp" (voice.py) auch greift, während er spricht.
            # turn_timeout > Stille-Ende: sonst fragt er nach 7 s "Bist du noch da?", statt still aufzulegen
            "turn": {"turn_eagerness": "eager", "silence_end_call_timeout": 15, "turn_timeout": 20,
                     "transcribe_on_disabled_interruptions": True},
            "conversation": {"max_duration_seconds": 600,
                             "client_events": ["audio", "agent_response", "user_transcript",
                                               "agent_response_correction", "agent_tool_response"]},
        },
    )
    if existing:
        a = kwargs["conversation_config"]["agent"]
        current = agents.get(existing).conversation_config.agent.prompt
        follow_settings = follow_tool_update(api, current)
        tool_settings = agent_tool_settings(api, current, existing_settings=follow_settings)
        agents.update(existing, conversation_config={
            "agent": {"first_message": a["first_message"], "dynamic_variables": a["dynamic_variables"],
                      "prompt": {"prompt": PROMPT, "temperature": a["prompt"]["temperature"],
                                 "built_in_tools": a["prompt"]["built_in_tools"], **tool_settings}},
            "turn": kwargs["conversation_config"]["turn"],
            "tts": {"voice_id": VOICE_ID, "stability": 0.3},
            "conversation": kwargs["conversation_config"]["conversation"]})
        print("Agent aktualisiert.")
        return
    agent = agents.create(**kwargs)
    with open(ENV, "a") as f:
        f.write(f"\nELEVENLABS_AGENT_ID={agent.agent_id}\n")
    print("Agent angelegt:", agent.agent_id)
    print("Bearbeiten:", f"https://elevenlabs.io/app/agents/agents/{agent.agent_id}")
    print("Reden (Browser):", f"https://elevenlabs.io/app/talk-to?agent_id={agent.agent_id}")


if __name__ == "__main__":
    main()
