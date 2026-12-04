"""Clanki auf dem echten Roboter: Ablaufsteuerung + RealRobot (+ Sprache).

  uv run run.py            Befehle tippen: bring <werkzeug> | come | table <höhe> | release | stop | see | quit
  uv run run.py --voice    Sprache (Wake-Word bzw. Enter = reden)
"""
import os
import sys
import threading
import time

from brain import Brain
from real_robot import RealRobot
from robot import TOOLS

TICK = 0.05  # s; 20 Hz Regeltakt


def command(brain, line):
    """Eine getippte Zeile an die Ablaufsteuerung; -> Antworttext."""
    cmd, _, arg = line.strip().partition(" ")
    actions = {
        "bring": lambda: brain.bring(arg),
        "come": brain.come,
        "table": lambda: brain.set_table(arg),
        "release": brain.release,
        "stop": brain.stop,
        "see": brain.describe,
    }
    return actions[cmd]() if cmd in actions else f"Befehle: {', '.join(actions)}, quit. Werkzeuge: {', '.join(TOOLS)}"


def main():
    robot = RealRobot()
    voice = None

    def say(text):
        print(f"Clanki: {text}", flush=True)
        if voice:
            voice.report(text)

    brain = Brain(robot, say=say)
    if "--voice" in sys.argv:
        from voice import Voice
        voice = Voice(brain)
        voice.start()
    print(f"LiDAR: Modell {robot.lidar.info['model']}, {robot.lidar.health}. Tippe 'help'.", flush=True)

    def read_input():
        for line in sys.stdin:
            if line.strip() == "quit":
                break
            if voice and not line.strip():
                voice.wake()
            else:
                print(command(brain, line), flush=True)
        brain.stop()
        robot.stop()
        os._exit(0)  # aus dem Eingabe-Thread heraus den ganzen Prozess beenden

    threading.Thread(target=read_input, daemon=True).start()
    while True:
        brain.tick(TICK)
        time.sleep(TICK)


if __name__ == "__main__":
    main()
