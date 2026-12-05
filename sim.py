"""2D-Simulation: `uv run sim.py` (nur Tastatur), `--voice` (Sprache), `--cam SRC` (echte Tischkamera).

Mit --cam kommen die Werkzeuge auf dem Tisch aus der echten Erkennung statt aus Fantasiewerten.

Maus links ziehen = Person bewegen, rechts klicken = Hindernis setzen/entfernen.
"""
import math
import sys
import threading
import textwrap

import pygame

from alignment import axis_error
from brain import Brain
from robot import TOOLS, FakeRobot

S = 100  # Pixel pro Meter
KEYS = (
    "Folgen: A alle  F Kappe  G rote Haare  M Merkmal  C komm her  H hab's  S Stopp",
    "1-6 holen  Shift+1-6 drehen  Shift+A ausrichten  R Tisch neu  T Höhe  Leertaste reden",
)


def main():
    robot = FakeRobot()
    log = []
    voice = None

    def say(text):
        print(text)
        log.append(text)
        if voice:
            voice.report(text)

    brain = Brain(robot, say=say)
    if "--voice" in sys.argv:
        from voice import Voice
        voice = Voice(brain, log=lambda t: (print(t), log.append(t)))
        voice.start()

    cam = {}
    frame = None
    if "--cam" in sys.argv or "--image" in sys.argv:
        robot.observe_table({}, {})
        threading.Thread(target=watch_table, args=(cam,), daemon=True).start()

    pygame.init()
    room_w, room_h = int(robot.ROOM[0] * S), int(robot.ROOM[1] * S)
    screen = pygame.display.set_mode((room_w + 320, room_h + 46))
    pygame.display.set_caption("Clanki Sim")
    font = pygame.font.SysFont("monospace", 14)
    clock = pygame.time.Clock()
    to_px = lambda x, y: (int(x * S), int(room_h - y * S))
    to_m = lambda px, py: (px / S, (room_h - py) / S)
    levels = ["low", "grab", "handover"]

    while True:
        dt = clock.tick(30) / 1000
        snapshot = cam.pop("latest", None)
        if snapshot is not None:
            frame, centers, poses = snapshot
            robot.observe_table(centers, poses)
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 3 and e.pos[0] < room_w:
                mx, my = to_m(*e.pos)
                near = [o for o in robot.obstacles if math.hypot(o[0] - mx, o[1] - my) < o[2]]
                if near:
                    robot.obstacles.remove(near[0])
                else:
                    robot.obstacles.append((mx, my, 0.3))
            if e.type == pygame.KEYDOWN:
                k = e.unicode.lower()
                if e.mod & pygame.KMOD_SHIFT and pygame.K_1 <= e.key <= pygame.K_6:
                    if brain.state == "IDLE":
                        robot.rotate_tool(TOOLS[e.key - pygame.K_1], math.radians(30))
                elif k and k in "123456":
                    say(brain.bring(TOOLS[int(k) - 1]))
                elif k == "a" and e.mod & pygame.KMOD_SHIFT:
                    say(brain.align_all())
                elif k == "c":
                    say(brain.come())
                elif k == "a":
                    say(brain.follow("person"))
                elif k == "f":
                    say(brain.follow("white_cap"))
                elif k == "g":
                    say(brain.follow("red_hair"))
                elif k == "m":
                    robot.person_appearance = "red_hair" if robot.person_appearance == "white_cap" else "white_cap"
                elif k == "h":
                    brain.release()
                elif k == "s":
                    say(brain.stop())
                elif k == "r" and not robot.camera_table and brain.state == "IDLE" and not robot.busy():
                    robot.reset_tools()
                elif k == "t":
                    say(brain.set_table(levels[(levels.index(robot.level) + 1) % 3]))
                elif k == " " and voice:
                    voice.wake()
        if pygame.mouse.get_pressed()[0] and pygame.mouse.get_pos()[0] < room_w:
            robot.person_pos = list(to_m(*pygame.mouse.get_pos()))

        brain.tick(dt)
        robot.step(dt)

        # --- Raum ---
        screen.fill((24, 24, 28))
        pygame.draw.rect(screen, (40, 40, 46), (0, 0, room_w, room_h))
        for a, d in robot.scan():
            pygame.draw.line(screen, (70, 40, 40), to_px(robot.x, robot.y),
                             to_px(robot.x + d * math.cos(robot.th + a), robot.y + d * math.sin(robot.th + a)))
        for cx, cy, r in robot.obstacles:
            pygame.draw.circle(screen, (120, 120, 130), to_px(cx, cy), int(r * S))
        for side in (-1, 1):  # Kamera-Sichtfeld
            a = robot.th + side * robot.CAM_FOV / 2
            pygame.draw.line(screen, (60, 90, 60), to_px(robot.x, robot.y),
                             to_px(robot.x + 6 * math.cos(a), robot.y + 6 * math.sin(a)))
        head_color = (225, 225, 225) if robot.person_appearance == "white_cap" else (196, 74, 40)
        pygame.draw.circle(screen, head_color, to_px(*robot.person_pos), 25)
        seen = robot.person() is not None
        pygame.draw.circle(screen, (80, 160, 230), to_px(robot.x, robot.y), int(robot.RADIUS * S))
        pygame.draw.line(screen, (255, 255, 255), to_px(robot.x, robot.y),
                         to_px(robot.x + 0.4 * math.cos(robot.th), robot.y + 0.4 * math.sin(robot.th)), 3)

        # --- Seitenleiste ---
        x0 = room_w + 10
        lines = [f"Zustand: {brain.state}", f"Person gesehen: {'ja' if seen else 'nein'}",
                 f"Tisch: {robot.level}", f"Arm: {robot.arm} {robot.holding or ''}",
                 f"v={robot.v:.2f} m/s  w={robot.w:.2f}", "", "Tisch (Draufsicht):"]
        for i, text in enumerate(lines):
            screen.blit(font.render(text, True, (220, 220, 220)), (x0, 10 + i * 18))
        log_y = 310
        if frame is not None:  # echtes Kamerabild statt Schema
            f = frame
            img = pygame.image.frombuffer(f[..., ::-1].tobytes(), (f.shape[1], f.shape[0]), "RGB")
            screen.blit(pygame.transform.smoothscale(img, (300, 225)), (x0, 145))
            screen.blit(font.render(", ".join(robot.tools()) or "keine Werkzeuge", True, (220, 220, 220)), (x0, 375))
            log_y = 400
        else:
            table = pygame.Rect(x0, 145, 300, 180)
            draw_table(screen, font, table, robot)
            log_y = table.bottom + 12
        log_rows = (room_h - log_y) // 18
        log_width = (screen.get_width() - x0 - 8) // font.size("0")[0]
        log_lines = [line for entry in log[-log_rows:] for line in textwrap.wrap(entry, log_width)]
        for i, text in enumerate(log_lines[-log_rows:]):
            screen.blit(font.render(text, True, (180, 200, 180)), (x0, log_y + i * 18))
        for i, line in enumerate(KEYS):
            screen.blit(font.render(line, True, (150, 150, 150)), (8, room_h + 6 + i * 18))
        pygame.display.flip()


def draw_table(screen, font, area, robot):
    pygame.draw.rect(screen, (60, 50, 40), area)
    poses = robot.tool_poses()
    active = robot.active_nudge
    scale = area.height / 0.40  # Pixel pro Meter
    origin = (area.centerx, area.bottom - 8)
    heading = 0.0
    center = (0.0, 0.0)
    if active:
        name, nudge = active
        # Vergrößerte Ansicht aus Greiferrichtung: +y ist links, +x zeigt nach vorn.
        heading = nudge.bearing
        center = nudge.anchor
        scale = (area.height - 56) / (1.35 * nudge.pose.length)
        offset = round(0.45 * nudge.radius * scale)
        direction = 1 if math.cos(nudge.start_angle - heading) >= 0 else -1
        origin = (area.centerx + offset, area.centery + direction * offset)

    def px(x, y):
        dx, dy = x - center[0], y - center[1]
        forward = dx * math.cos(heading) + dy * math.sin(heading)
        left = -dx * math.sin(heading) + dy * math.cos(heading)
        return round(origin[0] - scale * left), round(origin[1] - scale * forward)

    if not active:
        pygame.draw.circle(screen, (150, 150, 150), origin, 6)

    for tool, pose in poses.items():
        if active and tool != name:
            continue
        radial = math.atan2(pose.y, pose.x)
        dx, dy = math.cos(radial) * pose.length * 0.65, math.sin(radial) * pose.length * 0.65
        guides = area.inflate(0, -2 * (font.get_height() + 6)) if active else area
        axis = guides.clipline(px(pose.x - dx, pose.y - dy), px(pose.x + dx, pose.y + dy))
        if axis:
            pygame.draw.line(screen, (165, 165, 165), *axis, 2)
        half_span = (pose.length - pose.width) / 2
        dx, dy = math.cos(pose.angle) * half_span, math.sin(pose.angle) * half_span
        tips = (px(pose.x - dx, pose.y - dy), px(pose.x + dx, pose.y + dy))
        width = max(3, round(pose.width * scale))
        tool_color = (218, 147, 78)
        pygame.draw.line(screen, tool_color, *tips, width)
        for tip in tips:
            pygame.draw.circle(screen, tool_color, tip, width // 2)
        if not active:
            x, y = px(pose.x, pose.y)
            screen.blit(font.render(str(TOOLS.index(tool) + 1), True, (255, 255, 255)), (x + 5, y - 16))

    if active:
        degrees = abs(math.degrees(axis_error(poses[name])))
        label = f"{name} {degrees:.1f}° · Sollachse grau"
        screen.blit(font.render(label, True, (220, 220, 220)), (area.left + 5, area.top + 3))
        path = [px(*nudge.contact(i / 16)) for i in range(17)]
        pygame.draw.lines(screen, (171, 151, 106), False, path, 2)
        left_jaw, right_jaw = (255, 219, 104), (94, 210, 216)
        pygame.draw.circle(screen, right_jaw, px(*nudge.pivot), 5)
        pygame.draw.circle(screen, left_jaw, px(*nudge.contact(robot.nudge_fraction)), 5)
        left_label = font.render("Backe links", True, left_jaw)
        right_label = font.render("Anschlag rechts", True, right_jaw)
        screen.blit(left_label, left_label.get_rect(bottomleft=(area.left + 5, area.bottom - 3)))
        screen.blit(right_label, right_label.get_rect(bottomright=(area.right - 5, area.bottom - 3)))


def watch_table(cam):
    """Neuesten Kamera-Snapshot bereitstellen. Die Simulation übernimmt ihn im Hauptthread."""
    import vision
    v, grab = vision.Vision(("table",)), vision.open_source(sys.argv)
    while True:
        frame = v.rectify_table(grab())
        dets = [d for d in v.detect(frame) if d["name"] in TOOLS]
        if v.H is not None:
            centers = v.tools(dets)
        else:  # ponytail: Platzhalter-Abbildung, bis calib.json existiert
            h, w = frame.shape[:2]
            centers = {d["name"]: (0.12 + 0.23 * (1 - d["center"][1] / h), 0.15 - 0.3 * d["center"][0] / w)
                       for d in dets}
        vision.draw(frame, dets, v)
        cam["latest"] = frame, centers, v.tool_poses(dets)


if __name__ == "__main__":
    main()
