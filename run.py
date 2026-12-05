"""Clanki auf dem echten Roboter: Ablaufsteuerung + RealRobot (+ Sprache).

  uv run run.py            Befehle tippen, mit help anzeigen
  uv run run.py --sim      dieselben Befehle ohne Hardware ausprobieren
  uv run run.py --voice    Sprache (Wake-Word bzw. Enter = reden)
  --http [PORT]            Stream + Knöpfe im Browser (Standard 8080)
  --full                  Kamera und Radar im Vollbild am Pi-Monitor
  --face                  Clankis Gesicht im Vollbild (Leertaste: reden, Escape: beenden)
"""
import os
import sys
import threading
import time

from alignment import DEFAULT_TOLERANCE_DEG
from brain import Brain
from real_robot import CHAT, RealRobot, compose, serve
from robot import TOOLS, FakeRobot

TICK = 0.05  # s; 20 Hz Regeltakt


COMMANDS = ("bring NAME [Grad] | check-tool NAME [Grad] | align-all [Grad] | "
            "come | follow [person|white_cap|red_hair] | folge mir | light on|off | "
            "grip | open | fistbump | armstatus | release | stop | see | quit")


def command(brain, line):
    """Eine getippte Zeile an die Ablaufsteuerung; -> Antworttext."""
    cmd, *args = line.split() or [""]
    if cmd.casefold() == "folge" and [arg.casefold() for arg in args] == ["mir"]:
        return brain.follow()
    if cmd in ("bring", "check-tool"):
        if 1 <= len(args) <= 2:
            action = brain.bring if cmd == "bring" else brain.check_tool
            return action(*args)
        return f"Aufruf: {cmd} NAME [Grad]"
    if cmd == "align-all":
        if len(args) <= 1:
            return brain.align_all(*args)
        return "Aufruf: align-all [Grad]"
    if cmd == "light":
        if args not in (["on"], ["off"]):
            return "Aufruf: light on|off"
        return brain.set_arm_light(args == ["on"])
    actions = {
        "come": brain.come,
        "follow": lambda: brain.follow(" ".join(args)) if args else brain.follow(),
        "release": lambda: brain.open_grip() if brain.state == "IDLE" and brain.robot.holding is None else brain.release(),
        "grip": brain.grip,
        "open": brain.open_grip,
        "fistbump": brain.fistbump,
        "armstatus": lambda: brain.operator_status,
        "stop": brain.stop,
        "see": brain.describe,
    }
    if cmd in actions:
        return actions[cmd]()
    return (f"Befehle: {COMMANDS}\n"
            f"Grad = erlaubte Abweichung von der radialen Lage (0 bis 90, Standard {DEFAULT_TOLERANCE_DEG:g}). "
            f"Werkzeuge: {', '.join(TOOLS)}")


def main():
    simulation = "--sim" in sys.argv
    if simulation and ("--full" in sys.argv or "--http" in sys.argv):
        raise SystemExit("--sim startet die Konsole, sim.py die grafische Simulation.")
    if "--face" in sys.argv and "--full" in sys.argv:
        raise SystemExit("Für den Monitor entweder --face (Gesicht) oder --full (Diagnose) wählen.")
    robot = FakeRobot() if simulation else RealRobot()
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
    robot.vision_brain = brain
    # CLANKI_VOICE=0 (z. B. in ~/.config/clanki.env): ohne ElevenLabs, Steuerung nur über Browser/Tastatur
    if "--voice" in sys.argv and os.environ.get("CLANKI_VOICE", "1") != "0":
        from voice import Voice
        voice = Voice(brain, log=chat_log)
        voice.start()
    if "--http" in sys.argv:
        i = sys.argv.index("--http")
        port = int(sys.argv[i + 1]) if i + 1 < len(sys.argv) and sys.argv[i + 1].isdigit() else 8080
        serve(robot, port, wake=voice.wake if voice else None, stop=brain.stop,
              command=lambda line: command(brain, line),
              abort=lambda: brain.state != "IDLE" and brain.stop(),  # nur einen laufenden Auftrag abbrechen
              brain=brain)
    device = "Simulation" if simulation else f"LiDAR: Modell {robot.lidar.info['model']}, {robot.lidar.health}"
    print(f"{device}. Tippe 'help'.", flush=True)

    def read_input():
        for line in sys.stdin:
            if line.strip() == "quit":
                brain.stop()
                if not simulation:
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
    face = None
    if "--face" in sys.argv:
        import pygame
        from face_display import FacePlayer, open_face_screen

        try:
            player = FacePlayer()
            screen = open_face_screen(player, full=True)
            if pygame.display.get_driver() == "offscreen":
                raise pygame.error("Kein Monitor für SDL gefunden")
            face = player
            redraw_events = (
                pygame.WINDOWEXPOSED, pygame.WINDOWSHOWN, pygame.WINDOWRESTORED,
                pygame.WINDOWFOCUSGAINED, pygame.WINDOWSIZECHANGED,
            )
        except pygame.error as e:
            pygame.display.quit()
            print(f"Kein Bildschirm, ohne Gesicht weiter: {e}", flush=True)
    n = 0
    last_tick = time.monotonic()
    try:
        while True:
            started = time.monotonic()
            elapsed = started - last_tick
            brain.tick(elapsed)
            if simulation:
                robot.step(elapsed)
            last_tick = started
            n += 1
            if face:
                refresh = False
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        return
                    if event.type in redraw_events:
                        refresh = True
                    if event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE:
                            return
                        if event.key == pygame.K_SPACE and voice:
                            voice.wake()
                if face.draw(screen, brain.face, force=refresh):
                    pygame.display.flip()
            elif full and n % 4 == 0:  # Bildschirm mit 5 Hz reicht
                cv2.imshow("Clanki", compose(robot))
                cv2.waitKey(1)
            time.sleep(max(0.0, TICK - (time.monotonic() - started)))
    finally:
        if face:
            try:
                if not simulation:
                    robot.stop()
            finally:
                pygame.display.quit()


if __name__ == "__main__":
    main()
