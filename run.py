"""Clanki auf dem echten Roboter: Ablaufsteuerung + RealRobot (+ Sprache).

  uv run run.py            Befehle tippen: bring <werkzeug> | come | follow [person|white_cap|red_hair] | folge mir
                           table <höhe> | release | stop | see | quit
  uv run run.py --voice    Sprache (Wake-Word bzw. Enter = reden)
  --http [PORT]            Stream + Knöpfe im Browser (Standard 8080), --full Vollbild am Pi-Monitor
"""
import os
import sys
import threading
import time

from brain import Brain
from real_robot import CHAT, RealRobot, compose, serve
from robot import TOOLS

TICK = 0.05  # s; 20 Hz Regeltakt


def command(brain, line):
    """Eine getippte Zeile an die Ablaufsteuerung; -> Antworttext."""
    cmd, _, arg = line.strip().partition(" ")
    if cmd.casefold() == "folge" and arg.strip().casefold() == "mir":
        return brain.follow()
    actions = {
        "bring": lambda: brain.bring(arg),
        "come": brain.come,
        "follow": lambda: brain.follow(arg.strip()) if arg.strip() else brain.follow(),
        "table": lambda: brain.set_table(arg),
        "release": brain.release,
        "stop": brain.stop,
        "see": brain.describe,
    }
    return actions[cmd]() if cmd in actions else (
        f"Befehle: {', '.join(actions)}, quit. follow nutzt das gewählte Ziel. Möglich sind auch "
        f"follow person, follow white_cap und follow red_hair. Werkzeuge: {', '.join(TOOLS)}")


def main():
    robot = RealRobot()
    voice = None

    def say(text):
        print(f"Clanki: {text}", flush=True)
        CHAT.append(f"Clanki: {text}")
        if voice:
            voice.report(text)

    def chat_log(text):  # Gesprächszeilen vom Voice-Agenten ("Du: …", "Clanki: …")
        print(text, flush=True)
        CHAT.append(text)

    brain = Brain(robot, say=say)
    # CLANKI_VOICE=0 (z. B. in ~/.config/clanki.env): ohne ElevenLabs, Steuerung nur über Browser/Tastatur
    if "--voice" in sys.argv and os.environ.get("CLANKI_VOICE", "1") != "0":
        from voice import Voice
        voice = Voice(brain, log=chat_log)
        voice.start()
    if "--http" in sys.argv:
        i = sys.argv.index("--http")
        port = int(sys.argv[i + 1]) if i + 1 < len(sys.argv) and sys.argv[i + 1].isdigit() else 8080
        serve(robot, port, wake=voice.wake if voice else None, stop=brain.stop, brain=brain,
              command=lambda line: command(brain, line),
              abort=lambda: brain.state != "IDLE" and brain.stop())  # nur einen laufenden Auftrag abbrechen
    print(f"LiDAR: Modell {robot.lidar.info['model']}, {robot.lidar.health}. Tippe 'help'.", flush=True)

    def read_input():
        for line in sys.stdin:
            if line.strip() == "quit":
                brain.stop()
                robot.stop()
                os._exit(0)  # aus dem Eingabe-Thread heraus den ganzen Prozess beenden
            if voice and not line.strip():
                voice.wake()
            else:
                print(command(brain, line), flush=True)
        # stdin zu (Hintergrundbetrieb ohne Tastatur): weiterlaufen, Bedienung über Sprache/Browser

    threading.Thread(target=read_input, daemon=True).start()
    # Ohne laufenden Desktop bricht Qt hart ab (nicht abfangbar): vorher nach dem X-Socket sehen
    display = os.environ.get("DISPLAY", "")
    full = "--full" in sys.argv and os.path.exists(f"/tmp/.X11-unix/X{display.lstrip(':').split('.')[0] or 0}")
    if "--full" in sys.argv and not full:
        print("Kein Bildschirm/Desktop gefunden, ohne Vollbild weiter.", flush=True)
    if full:
        import cv2
        try:
            cv2.namedWindow("Clanki", cv2.WINDOW_NORMAL)
            cv2.setWindowProperty("Clanki", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        except cv2.error as e:  # kein Monitor/Desktop: ohne Vollbild weiter, Stream und Sprache laufen trotzdem
            print(f"Kein Bildschirm, ohne Vollbild weiter: {e}", flush=True)
            full = False
    n = 0
    last_tick = time.monotonic()
    while True:
        started = time.monotonic()
        brain.tick(started - last_tick)
        last_tick = started
        n += 1
        if full and n % 4 == 0:  # Bildschirm mit 5 Hz reicht
            cv2.imshow("Clanki", compose(robot))
            cv2.waitKey(1)
        time.sleep(max(0.0, TICK - (time.monotonic() - started)))


if __name__ == "__main__":
    main()
