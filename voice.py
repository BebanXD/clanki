"""Wake-Word lokal (openWakeWord), danach ElevenLabs-Agent mit Client-Tools.

Env (aus .env im Projektordner): ELEVENLABS_API_KEY, ELEVENLABS_AGENT_ID, optional CLANKI_WAKEWORD (Pfad zu .onnx).
"""
import os
import threading
import time

import numpy as np
import openwakeword
import pyaudio
from elevenlabs.client import ElevenLabs
from elevenlabs.conversational_ai.conversation import ClientTools, Conversation
from elevenlabs.conversational_ai.default_audio_interface import DefaultAudioInterface
from openwakeword.model import Model

# "hey clanki" (selbst trainiert, siehe docs/entscheidungen.md); "hey jarvis" nur als Rückfall
_OWN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models/hey_clanki.onnx")
WAKEWORD = os.environ.get("CLANKI_WAKEWORD") or (_OWN if os.path.exists(_OWN) else os.path.join(
    os.path.dirname(openwakeword.__file__), "resources/models/hey_jarvis_v0.1.onnx"))
THRESHOLD = 0.5  # Kalibrierknopf: 0.3 wenn echte Stimmen überhört werden; "Hey Frankie" löst schon jetzt aus
STOP_WORDS = ("stopp", "stop", "halt")
ENV = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")


def load_env():
    """.env in os.environ übernehmen (vorhandene Variablen gewinnen). Muss vor dem ElevenLabs-Client laufen."""
    if os.path.exists(ENV):
        for line in open(ENV):
            key, sep, value = line.strip().partition("=")
            if sep and not key.startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip('"\''))


class Voice:
    def __init__(self, brain, log=print):
        self.brain, self.log = brain, log
        load_env()
        self.client = ElevenLabs(api_key=os.environ["ELEVENLABS_API_KEY"])
        self.agent_id = os.environ["ELEVENLABS_AGENT_ID"]
        self.wakeword = Model(wakeword_model_paths=[WAKEWORD])
        self.trigger = threading.Event()
        self.conv = None

    def start(self):
        threading.Thread(target=self._loop, daemon=True).start()

    def wake(self):
        """Wie das Wake-Word, für Taste/Knopf (Push-to-Talk-Notlösung)."""
        self.trigger.set()

    def report(self, text):
        """Statusmeldung vom Roboter, die der Agent aussprechen soll."""
        conv = self.conv
        if conv is None:
            # ponytail: ohne laufende Session nur Log, ggf. später Session dafür öffnen
            self.log(f"(nicht gesprochen) {text}")
            return
        try:
            conv.send_user_message(f"[Status vom Roboter] {text}")
        except RuntimeError as e:
            self.log(f"Status ging nicht raus: {e}")

    def _tools(self):
        b = self.brain
        t = ClientTools()
        t.register("bring_tool", lambda p: b.bring(p.get("tool", "")))
        t.register("come_here", lambda p: b.come())
        t.register("set_table", lambda p: b.set_table(p.get("level", "")))
        t.register("release", lambda p: b.release())
        t.register("stop", lambda p: b.stop())
        t.register("what_do_you_see", lambda p: b.describe())
        return t

    def _heard(self, text):
        self.log(f"Du: {text}")
        if any(w in text.lower() for w in STOP_WORDS):
            self.brain.stop()  # ohne Umweg übers Sprachmodell

    def _loop(self):
        while True:
            try:
                self._wait_for_wake()
                self.log("Clanki hört zu …")
                self.conv = Conversation(
                    self.client, self.agent_id, requires_auth=True,
                    audio_interface=DefaultAudioInterface(),
                    client_tools=self._tools(),
                    callback_agent_response=lambda r: self.log(f"Clanki: {r}"),
                    callback_user_transcript=self._heard,
                )
                self.conv.start_session()
                self.conv.wait_for_session_end()
                self.log("Session beendet, warte auf Wake-Word.")
            except Exception as e:  # Mikro kurz belegt, Netz weg …: nicht still sterben, gleich nochmal
                self.log(f"Sprache gestört, neuer Versuch: {e}")
                time.sleep(2)
            finally:
                self.conv = None

    def _wait_for_wake(self):
        pa = pyaudio.PyAudio()
        stream = pa.open(rate=16000, channels=1, format=pyaudio.paInt16, input=True, frames_per_buffer=1280)
        try:
            while not self.trigger.is_set():
                frame = np.frombuffer(stream.read(1280, exception_on_overflow=False), dtype=np.int16)
                if max(self.wakeword.predict(frame).values()) > THRESHOLD:
                    break
        finally:
            stream.close()
            pa.terminate()
            self.wakeword.reset()
            self.trigger.clear()


if __name__ == "__main__":
    # Selbsttest ohne ElevenLabs: Tool-Handler landen bei der Ablaufsteuerung.
    from types import SimpleNamespace

    from brain import Brain
    from robot import FakeRobot

    brain = Brain(FakeRobot(), say=lambda t: None)
    tools = Voice._tools(SimpleNamespace(brain=brain)).tools
    call = lambda name, **p: tools[name][0](p)
    assert "hole" in call("bring_tool", tool="ratchet")
    assert "nicht auf dem Tisch" in call("bring_tool", tool="hammer")
    assert "Unbekannte Höhe" in call("set_table", level="ganz oben")
    assert "ratchet" in call("what_do_you_see")
    for name in ("come_here", "release", "stop"):
        call(name)
    v = SimpleNamespace(brain=brain, log=lambda t: None)
    Voice._heard(v, "Stopp, sofort!")
    assert brain.q.queue[-1] == ("stop", None)
    print("ok")
