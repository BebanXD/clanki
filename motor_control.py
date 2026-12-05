"""Windows control panel for Clanki's Waveshare servo bus."""

from itertools import count
from math import cos, isfinite, radians, sin
from queue import Empty, PriorityQueue, Queue
from threading import Event, Thread
from time import monotonic
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

from motor_bus import (
    BAUD_RATES,
    COUNTS_PER_TURN,
    DEFAULT_RPM,
    MAX_RPM,
    MAX_TURNS,
    MOTOR_OVERHEAT,
    ST3215,
    ServoBus,
    enumerate_ports,
)


MOVE_TYPES = {
    "Relativer Winkel (°)": "degrees",
    "Absoluter Winkel (°)": "angle",
    "Relative Umdrehungen": "turns",
}
MODE_NAMES = {0: "Winkelmodus", 1: "Drehzahlmodus", 2: "PWM-Modus", 3: "Umdrehungsmodus"}
TARGETED = {"move", "stop", "set_mode", "change_id"}

BACKGROUND = "#101827"
PANEL = "#182337"
INSET = "#101b2c"
EDGE = "#344662"
TEXT = "#edf5ff"
MUTED = "#aebed3"
ACCENT = "#67e2ba"
BLUE = "#83b9ff"
WARM = "#ffca78"
HOT = "#ff9b9f"


def reports_motion(motor):
    return bool(motor.rpm) or bool(motor.torque and motor.moving)


class BusWorker:
    """Keep serial traffic off the Tk thread and serialize access to the bus."""

    def __init__(self):
        self.tasks = PriorityQueue()
        self.events = Queue()
        self.sequence = count()
        self.cancel_scan = Event()
        self.bus = None
        self.connection = None
        self.motors = {}
        self.offline = set()
        self.motions = {}
        self.next_poll = 0
        self.next_idle = 0
        self.idle_index = 0
        Thread(target=self._serve, daemon=True).start()

    def submit(self, action, *args):
        urgent = action in {"stop", "stop_all", "close"}
        if urgent:
            self.cancel_scan.set()
        if action == "scan":
            self.cancel_scan.clear()
        self.tasks.put((0 if urgent else 1, next(self.sequence), action, args))

    def _emit(self, event, *args):
        self.events.put((event, args))

    def _serve(self):
        while True:
            try:
                _, _, action, args = self.tasks.get(timeout=0.07)
            except Empty:
                self._poll()
                continue
            motor_id = args[0] if action in TARGETED else None
            try:
                if action == "close":
                    self._close()
                else:
                    getattr(self, f"_{action}")(*args)
            except Exception as error:
                self._emit("error", str(error), motor_id)
            finally:
                self._emit("done", action, motor_id)
            if action == "close":
                return

    def _publish(self, motor):
        self.motors[motor.id] = motor
        self.offline.discard(motor.id)
        self._emit("motor", motor)

    def _scan(self, port, baud):
        if self.motions:
            raise RuntimeError("Vor der Suche aktive Bewegungen beenden oder stoppen.")
        new_connection = self.connection != (port, baud)
        if new_connection:
            if self.bus is not None:
                self.bus.close()
            self.bus = None
            self.connection = None
            self.motors.clear()
            self.offline.clear()
            self._emit("scan_result", [], None, set())
        if self.bus is None:
            self._open_bus(port, baud)

        try:
            motors = self.bus.scan(cancel=self.cancel_scan)
        except OSError:
            # Windows can leave an invalid handle behind after USB is reconnected.
            self.offline.update(self.motors)
            self._emit("scan_result", list(self.motors.values()), self.connection, set(self.offline))
            try:
                self.bus.close()
            except OSError:
                pass
            self.bus = None
            if self.cancel_scan.is_set():
                self._emit("status", "Suche abgebrochen.")
                return
            self._open_bus(port, baud)
            motors = self.bus.scan(cancel=self.cancel_scan)
        canceled = self.cancel_scan.is_set()
        found = {motor.id: motor for motor in motors}
        if not canceled:
            self.offline = self.motors.keys() - found.keys()
        self.motors.update(found)
        self.offline.difference_update(found)
        self._emit("scan_result", list(self.motors.values()), self.connection, set(self.offline))
        if canceled:
            self._emit("status", "Suche abgebrochen.")
        elif len(motors) == 1:
            self._emit("status", "Nur eine Bus-ID sichtbar. Jeder Servo braucht eine eindeutige Bus-ID.")
        elif motors:
            self._emit("status", f"{len(motors)} Motoren an {port} bei {baud:,} Baud gefunden.")
        else:
            self._emit("status", f"Keine Antwort an {port}. Versorgung, Jumper B und Baudrate prüfen.")

    def _open_bus(self, port, baud):
        try:
            self.bus = ServoBus(port, baud)
        except OSError as error:
            raise RuntimeError(
                f"{port} lässt sich nicht öffnen. USB prüfen oder andere Programme für den Anschluss schließen. {error}"
            ) from error
        self.connection = (port, baud)

    def _move(self, motor_id, kind, value, rpm, hold, canceled):
        if canceled.is_set():
            return
        if motor_id in self.motions:
            raise RuntimeError(f"Motor {motor_id} bewegt sich bereits.")
        motion = self.bus.start_move(motor_id, kind, value, rpm, hold)
        if not motion.delta:
            self._emit("status", "Sollwinkel bereits erreicht.", motor_id)
            return
        self.motions[motor_id] = motion
        self._emit("active", set(self.motions))
        self._emit("status", f"Bewegung mit {motion.rpm:.2f} U/min gestartet.", motor_id)

    def _poll(self):
        now = monotonic()
        if self.motions and now >= self.next_poll:
            self.next_poll = now + 0.1
            for motor_id, motion in list(self.motions.items()):
                if not self.tasks.empty():
                    break
                try:
                    motor, finished = self.bus.poll(motion)
                    self._publish(motor)
                except Exception as error:
                    finished = True
                    self._emit("error", str(error), motor_id)
                else:
                    if finished:
                        detail = "Position wird gehalten" if motion.hold else "Haltekraft aus"
                        if motion.minimum_voltage is not None:
                            detail += f" · min. {motion.minimum_voltage:.1f} V · max. {motion.peak_current:.2f} A"
                        self._emit("status", f"Sollwert erreicht · {detail}.", motor_id)
                if finished:
                    del self.motions[motor_id]
                    self._emit("active", set(self.motions))
        if self.motors and now >= self.next_idle and self.tasks.empty():
            self.next_idle = now + 0.5
            motor_ids = list(self.motors)
            motor_id = motor_ids[self.idle_index % len(motor_ids)]
            self.idle_index += 1
            if motor_id in self.motions:
                return
            try:
                self._publish(self.bus.read_motor(motor_id))
            except Exception:
                if motor_id not in self.offline:
                    self.offline.add(motor_id)
                    self._emit("offline", motor_id)

    def _stop(self, motor_id):
        try:
            self._publish(self.bus.stop(motor_id))
        except Exception as error:
            raise RuntimeError(f"Stopp für Motor {motor_id} ungeprüft. Strom trennen. {error}") from error
        self.motions.pop(motor_id, None)
        self._emit("active", set(self.motions))
        self._emit("status", "Gestoppt · Haltekraft aus.", motor_id)

    def _stop_all(self):
        self._stop_many([*self.motions, *sorted(self.motors.keys() - self.motions.keys())])

    def _stop_many(self, motor_ids):
        failures = []
        for motor_id in motor_ids:
            try:
                self._stop(motor_id)
            except Exception as error:
                failures.append(str(error))
                self._emit("error", str(error), motor_id)
        if failures:
            raise RuntimeError("Stopp nicht bestätigt. " + " ".join(failures))
        if motor_ids:
            self._emit("status", f"{len(motor_ids)} Motoren gestoppt. Haltekraft aus.")

    def _change_id(self, motor_id, new_id):
        if self.motions or self.motors.keys() - self.offline != {motor_id}:
            raise RuntimeError("Nur den Zielservo anschließen, Bewegung beenden und erneut suchen.")
        motor = self.bus.change_id(motor_id, new_id)
        self.motors.pop(motor_id, None)
        self.offline.discard(motor_id)
        self.motors[motor.id] = motor
        self._emit("id_changed", motor_id, motor)
        self._emit("status", f"Bus-ID von {motor_id} auf {motor.id} geändert.")

    def _set_mode(self, motor_id, mode):
        if self.motions:
            raise RuntimeError("Vor einem Moduswechsel alle Bewegungen beenden.")
        motor = self.bus.set_mode(motor_id, mode)
        self._publish(motor)
        self._emit("status", f"{MODE_NAMES[mode]} eingestellt.", motor_id)

    def _close(self):
        try:
            self._stop_many(list(self.motions))
        finally:
            if self.bus is not None:
                self.bus.close()


class MotorCard(ttk.Frame):
    """One servo's telemetry and independently retained command inputs."""

    def __init__(self, parent, app, motor):
        super().__init__(parent, style="Motor.TFrame", padding=16)
        self.app = app
        self.motor_id = motor.id
        self.motor = motor
        self.stale = False
        self.command_mode = None
        self.fault_latched = False
        self.armed = tk.BooleanVar(master=self)
        self.kind = tk.StringVar(master=self)
        self.amount = tk.StringVar(master=self)
        self.rpm = tk.StringVar(master=self, value=str(DEFAULT_RPM))
        self.hold = tk.BooleanVar(master=self)
        self.message = tk.StringVar(master=self)
        self.accent = (BLUE, ACCENT, "#c8a9ff", "#ffba88")[motor.id % 4]
        self.columnconfigure(0, weight=1)
        self._build()
        self.update_motor(motor)

    def _build(self):
        heading = ttk.Frame(self, style="Panel.TFrame")
        heading.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        heading.columnconfigure(0, weight=1)
        title = ttk.Label(heading, text=f"Motor {self.motor_id}", style="MotorTitle.TLabel")
        title.configure(foreground=self.accent)
        title.grid(row=0, column=0, sticky="w")
        self.arm_button = ttk.Checkbutton(
            heading, text="Steuerung freigeben", variable=self.armed,
            style="Motor.TCheckbutton", command=lambda: self.app.toggle_arm(self),
        )
        self.arm_button.grid(row=0, column=1, rowspan=2, sticky="e")
        self.mode_label = ttk.Label(heading, style="PanelMuted.TLabel")
        self.mode_label.grid(row=1, column=0, sticky="w")

        telemetry = ttk.Frame(self, style="Inset.TFrame", padding=(13, 11))
        telemetry.grid(row=1, column=0, sticky="ew")
        telemetry.columnconfigure((0, 1), weight=1, uniform="telemetry")
        thermal = ttk.Frame(telemetry, style="Inset.TFrame")
        thermal.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        ttk.Label(thermal, text="Temperatur", style="InsetMuted.TLabel").pack(anchor="w")
        self.temperature = ttk.Label(thermal, style="Reading.TLabel")
        self.temperature.pack(anchor="w")
        self.temperature_limit = ttk.Label(thermal, style="InsetMuted.TLabel")
        self.temperature_limit.pack(anchor="w")
        self.heat_track = tk.Canvas(thermal, width=108, height=10, background=INSET, highlightthickness=0)
        self.heat_track.pack(fill="x", pady=(7, 0))
        self.heat_track.bind("<Configure>", lambda event: self._draw_instruments())

        axis = ttk.Frame(telemetry, style="Inset.TFrame")
        axis.grid(row=0, column=1, sticky="nsew")
        axis.columnconfigure(1, weight=1)
        self.axis_plot = tk.Canvas(axis, width=48, height=52, background=INSET, highlightthickness=0)
        self.axis_plot.grid(row=0, column=0, rowspan=3, sticky="w", padx=(0, 6))
        self.axis_name = ttk.Label(axis, style="InsetMuted.TLabel")
        self.axis_name.grid(row=0, column=1, sticky="sw")
        self.axis_value = ttk.Label(axis, style="Axis.TLabel")
        self.axis_value.grid(row=1, column=1, sticky="w")
        self.axis_detail = ttk.Label(axis, style="InsetMuted.TLabel")
        self.axis_detail.grid(row=2, column=1, sticky="nw")

        stats = ttk.Frame(telemetry, style="Inset.TFrame")
        stats.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(12, 0))
        stats.columnconfigure((0, 1, 2), weight=1, uniform="stats")
        self.speed = self._metric(stats, 0, "Drehzahl")
        self.voltage = self._metric(stats, 1, "Spannung")
        self.current = self._metric(stats, 2, "Strom")
        self.motor_state = ttk.Label(telemetry, style="InsetMuted.TLabel")
        self.motor_state.grid(row=2, column=0, columnspan=2, sticky="w", pady=(8, 0))

        controls = ttk.Frame(self, style="Panel.TFrame")
        controls.grid(row=2, column=0, sticky="ew", pady=(12, 0))
        controls.columnconfigure((0, 1), weight=1, uniform="controls")
        ttk.Label(controls, text="Bewegung", style="PanelMuted.TLabel").grid(row=0, column=0, sticky="w")
        self.kind_box = ttk.Combobox(controls, textvariable=self.kind, state="readonly")
        self.kind_box.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(3, 8))
        self.kind_box.bind("<<ComboboxSelected>>", self._change_command)

        self.amount_label = ttk.Label(controls, style="PanelMuted.TLabel")
        self.amount_label.grid(row=2, column=0, sticky="w")
        ttk.Label(controls, text="Solldrehzahl (U/min)", style="PanelMuted.TLabel").grid(row=2, column=1, sticky="w")
        self.amount_box = ttk.Entry(controls, width=10, textvariable=self.amount)
        self.amount_box.grid(row=3, column=0, sticky="ew", padx=(0, 6), pady=(3, 0))
        self.rpm_box = ttk.Entry(controls, width=10, textvariable=self.rpm)
        self.rpm_box.grid(row=3, column=1, sticky="ew", padx=(6, 0), pady=(3, 0))
        self.hold_box = ttk.Checkbutton(
            controls, text="Position danach halten", variable=self.hold, style="Motor.TCheckbutton",
        )
        self.hold_box.grid(row=4, column=0, columnspan=2, sticky="w", pady=(7, 8))
        self.move_button = ttk.Button(
            controls, text="Bewegen", style="Primary.TButton", command=lambda: self.app.move(self),
        )
        self.move_button.grid(row=5, column=0, sticky="ew", padx=(0, 6))
        self.stop_button = ttk.Button(
            controls, text="Stopp", style="Stop.TButton", command=lambda: self.app.stop(self),
        )
        self.stop_button.grid(row=5, column=1, sticky="ew", padx=(6, 0))

        setup = ttk.Frame(self, style="Panel.TFrame")
        setup.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        self.mode_button = ttk.Button(setup, text="Modus ändern…", command=self._open_mode_menu)
        self.mode_button.pack(side="left")
        self.mode_menu = tk.Menu(self, tearoff=False)
        for mode in (0, 3):
            self.mode_menu.add_command(label=MODE_NAMES[mode], command=lambda target=mode: self.app.change_mode(self, target))
        self.id_button = ttk.Button(setup, text="Bus-ID ändern…", command=lambda: self.app.change_id(self))
        self.id_button.pack(side="right")
        self.card_status = ttk.Label(self, textvariable=self.message, style="PanelMuted.TLabel", wraplength=313)
        self.card_status.grid(row=4, column=0, sticky="ew", pady=(7, 0))
        self.bind("<Configure>", lambda event: self.card_status.configure(wraplength=max(200, event.width - 34)))

    def _metric(self, parent, column, name):
        metric = ttk.Frame(parent, style="Inset.TFrame")
        metric.grid(row=0, column=column, sticky="w")
        ttk.Label(metric, text=name, style="InsetMuted.TLabel").pack(anchor="w")
        value = ttk.Label(metric, style="InsetValue.TLabel")
        value.pack(anchor="w")
        return value

    def _open_mode_menu(self):
        for index, mode in enumerate((0, 3)):
            self.mode_menu.entryconfigure(index, state="disabled" if self.motor.mode == mode else "normal")
        try:
            self.mode_menu.tk_popup(self.mode_button.winfo_rootx(),
                                    self.mode_button.winfo_rooty() + self.mode_button.winfo_height())
        finally:
            self.mode_menu.grab_release()

    def update_motor(self, motor, *, stale=False, active=False):
        self.motor = motor
        self.stale = stale
        self.active = active
        if motor.mode != self.command_mode:
            self._default_command()
        self._render_readings()

    def _default_command(self):
        motor = self.motor
        self.command_mode = motor.mode
        if motor.mode == 3:
            choices = ("Relative Umdrehungen", "Relativer Winkel (°)")
            amount = "0,05"
        else:
            choices = ("Relativer Winkel (°)", "Absoluter Winkel (°)")
            forward = motor.max_position - motor.position
            backward = motor.position - motor.min_position
            five_degree_ticks = round(5 * COUNTS_PER_TURN / 360)
            direction = 1 if forward >= five_degree_ticks or forward >= backward else -1
            room = forward if direction == 1 else backward
            amount = ""
            if min(forward, backward) >= 0 and room > 0:
                value = direction * min(5, room * 360 / COUNTS_PER_TURN)
                amount = f"{value:.2f}".rstrip("0").rstrip(".").replace(".", ",")
        self.kind_box.configure(values=choices)
        self.kind.set(choices[0])
        self.amount.set(amount)
        self._change_command()

    def _change_command(self, event=None):
        kind = MOVE_TYPES[self.kind.get()]
        label = {
            "angle": "Zielwinkel (°)",
            "degrees": "Winkeländerung (±°)",
            "turns": "Umdrehungen (±)",
        }[kind]
        self.amount_label.configure(text=label)

    def _thermal_color(self):
        motor = self.motor
        if self.stale:
            return MUTED
        limit = motor.temperature_limit
        if motor.status & MOTOR_OVERHEAT or (limit is not None and motor.temperature >= limit):
            return HOT
        if limit is not None and limit - motor.temperature <= 10:
            return WARM
        return self.accent

    def _render_readings(self):
        motor = self.motor
        color = self._thermal_color()
        model = "ST3215" if motor.model == ST3215 else f"Modell {motor.model}"
        self.mode_label.configure(text=f"{model} · {MODE_NAMES.get(motor.mode, f'Modus {motor.mode}')}")
        self.temperature.configure(text=f"{motor.temperature} °C", foreground=color)
        limit = f"Limit {motor.temperature_limit} °C" if motor.temperature_limit is not None else "Limit unbekannt"
        self.temperature_limit.configure(text="Letzter Messwert" if self.stale else limit)
        turns = motor.mode == 3
        self.axis_name.configure(text="Noch zu drehen" if turns else "Position")
        position = motor.position / COUNTS_PER_TURN
        self.axis_value.configure(
            text=(f"{position:+.3f} U" if turns else f"{position * 360:.1f}°").replace(".", ","),
            foreground=MUTED if self.stale else TEXT,
        )
        low, high = (round(value * 360 / COUNTS_PER_TURN) for value in (motor.min_position, motor.max_position))
        self.axis_detail.configure(text=f"±{MAX_TURNS} U je Befehl" if turns else f"Bereich {low}–{high}°")
        self.speed.configure(text="—" if self.stale else f"{motor.rpm:.1f} U/min".replace(".", ","))
        self.voltage.configure(text="—" if self.stale else f"{motor.voltage:.1f} V".replace(".", ","))
        self.current.configure(text="—" if self.stale else f"{motor.current:.2f} A".replace(".", ","))
        other_faults = motor.status & ~MOTOR_OVERHEAT
        if self.stale:
            state = "Keine Antwort · Messwerte veraltet"
        elif color == HOT:
            state = "Überhitzt"
        elif color == WARM:
            state = "Nahe am Temperaturlimit"
        elif other_faults:
            state = f"Fehler 0x{other_faults:02X}"
        elif self.active or reports_motion(motor):
            state = "In Bewegung"
        elif motor.torque:
            state = "Position wird gehalten"
        else:
            state = "Haltekraft aus"
        if not self.stale and color in {HOT, WARM} and other_faults:
            state += f" · Fehler 0x{other_faults:02X}"
        self.motor_state.configure(text=state, foreground=color if color in {HOT, WARM} else MUTED)
        self._draw_instruments()

    def _draw_instruments(self):
        motor = self.motor
        thermal = self.heat_track
        thermal.delete("all")
        width = thermal.winfo_width()
        thermal.create_rectangle(0, 3, width, 8, fill=EDGE, outline="")
        if motor.temperature_limit and not self.stale:
            limit = motor.temperature_limit
            fraction = min(1.0, max(0.0, motor.temperature / limit))
            thermal.create_rectangle(0, 3, width * fraction, 8, fill=self._thermal_color(), outline="")
            threshold = width * max(0, limit - 10) / limit
            thermal.create_line(threshold, 1, threshold, 10, fill=WARM)

        plot = self.axis_plot
        plot.delete("all")
        color = MUTED if self.stale else self.accent
        position = motor.position / COUNTS_PER_TURN
        if motor.mode == 3:
            plot.create_line(5, 26, 43, 26, fill=EDGE, width=3)
            plot.create_line(24, 19, 24, 33, fill=EDGE, width=2)
            offset = min(1.0, max(-1.0, position / MAX_TURNS)) * 19
            plot.create_line(24, 26, 24 + offset, 26, fill=color, width=3)
        else:
            angle = radians(360 * position)
            plot.create_oval(5, 7, 43, 45, outline=EDGE, width=3)
            plot.create_line(24, 26, 24 + 14 * sin(angle), 26 - 14 * cos(angle), width=3, fill=color)
            plot.create_oval(22, 24, 26, 28, fill=color, outline="")

    def show_message(self, message, *, error=False, new_command=False):
        if new_command:
            self.fault_latched = False
        if self.fault_latched and not error:
            return
        self.fault_latched = error
        self.message.set(message)
        self.card_status.configure(foreground=HOT if error else MUTED)



class MotorControl:
    def __init__(self, root):
        self.root = root
        self.worker = BusWorker()
        self.cards = {}
        self.visible = set()
        self.online = set()
        self.active = set()
        self.pending = set()
        self.pending_moves = {}
        self.connection = None
        self.port_names = []
        self.closing = False
        self.fault_latched = False
        self.column_capacity = 2
        self.status = tk.StringVar(value="Seriellen Anschluss auswählen und nach Motoren suchen.")
        self.summary = tk.StringVar(value="Keine Motoren verbunden")
        self.port = tk.StringVar()
        self.baud = tk.StringVar(value=str(BAUD_RATES[0]))
        root.title("Clanki Motorsteuerung")
        root.minsize(630, 545)
        root.geometry("1050x690")
        root.configure(background=BACKGROUND)
        root.protocol("WM_DELETE_WINDOW", self._close)
        self._build()
        self._refresh_ports()
        self.port.trace_add("write", self._port_changed)
        self.baud.trace_add("write", self._port_changed)
        self._sync_controls()
        root.after(70, self._drain_events)
        if len(self.port_names) == 1:
            root.after_idle(self._scan)

    def _build(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", font=("Segoe UI", 10), background=BACKGROUND, foreground=TEXT)
        style.configure("Title.TLabel", font=("Segoe UI", 23, "bold"))
        style.configure("Muted.TLabel", foreground=MUTED)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("Motor.TFrame", background=PANEL, bordercolor=EDGE, borderwidth=1, relief="solid")
        style.configure("Inset.TFrame", background=INSET)
        style.configure("PanelMuted.TLabel", background=PANEL, foreground=MUTED)
        style.configure("MotorTitle.TLabel", background=PANEL, font=("Segoe UI", 18, "bold"))
        style.configure("Reading.TLabel", background=INSET, font=("Segoe UI", 22, "bold"))
        style.configure("Axis.TLabel", background=INSET, font=("Segoe UI", 17, "bold"))
        style.configure("InsetMuted.TLabel", background=INSET, foreground=MUTED, font=("Segoe UI", 9))
        style.configure("InsetValue.TLabel", background=INSET, font=("Segoe UI", 11, "bold"))
        style.configure("TButton", background=EDGE, bordercolor=EDGE, lightcolor=EDGE, darkcolor=EDGE, padding=(9, 5))
        style.map("TButton", background=[("disabled", PANEL), ("active", "#415976")],
                  foreground=[("disabled", "#8395ad")])
        style.configure("Primary.TButton", background=ACCENT, foreground="#101f20", font=("Segoe UI", 10, "bold"))
        style.map("Primary.TButton", background=[("disabled", EDGE), ("active", "#91f3d4")],
                  foreground=[("disabled", "#a4b2c7")])
        style.configure("Stop.TButton", background="#522c39", foreground="#ffc6c8", bordercolor="#6f3a49")
        style.map("Stop.TButton", background=[("disabled", PANEL), ("active", "#683749")],
                  foreground=[("disabled", "#8395ad")])
        for kind in ("TCombobox", "TEntry"):
            style.configure(kind, fieldbackground=INSET, foreground=TEXT, bordercolor=EDGE,
                            lightcolor=EDGE, darkcolor=EDGE, padding=4, insertcolor=TEXT, arrowcolor=TEXT)
            style.map(kind, fieldbackground=[("disabled", PANEL), ("readonly", INSET)],
                      foreground=[("disabled", "#8395ad"), ("readonly", TEXT)])
        style.configure("Motor.TCheckbutton", background=PANEL, indicatorbackground=INSET, indicatormargin=4)
        style.map("Motor.TCheckbutton", background=[("active", PANEL)],
                  indicatorbackground=[("selected", ACCENT)], foreground=[("disabled", "#8395ad")])
        style.configure("Vertical.TScrollbar", background=EDGE, troughcolor=BACKGROUND, bordercolor=BACKGROUND,
                        lightcolor=EDGE, darkcolor=EDGE, arrowcolor=MUTED)
        self.root.option_add("*TCombobox*Listbox.background", INSET)
        self.root.option_add("*TCombobox*Listbox.foreground", TEXT)

        frame = ttk.Frame(self.root, padding=(20, 13))
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(2, weight=1)

        header = ttk.Frame(frame)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text="Clanki Motorsteuerung", style="Title.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(header, textvariable=self.summary, style="Muted.TLabel").grid(row=0, column=1, sticky="e")

        connection = ttk.Frame(frame, style="Panel.TFrame", padding=(11, 8))
        connection.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        connection.columnconfigure(6, weight=1)
        ttk.Label(connection, text="Waveshare", style="PanelMuted.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 9))
        self.port_box = ttk.Combobox(connection, width=8, textvariable=self.port)
        self.port_box.grid(row=0, column=1, padx=(0, 7))
        self.refresh_button = ttk.Button(connection, text="Anschlüsse", command=self._refresh_ports)
        self.refresh_button.grid(row=0, column=2, padx=(0, 11))
        ttk.Label(connection, text="Baud", style="PanelMuted.TLabel").grid(row=0, column=3, padx=(0, 6))
        self.baud_box = ttk.Combobox(connection, width=9, state="readonly", values=BAUD_RATES, textvariable=self.baud)
        self.baud_box.grid(row=0, column=4, padx=(0, 8))
        self.scan_button = ttk.Button(connection, text="Motoren suchen", command=self._scan)
        self.scan_button.grid(row=0, column=5)
        self.stop_all_button = ttk.Button(connection, text="Alle stoppen", style="Stop.TButton", command=self._stop_all)
        self.stop_all_button.grid(row=0, column=7, padx=(8, 0))

        viewport = ttk.Frame(frame)
        viewport.grid(row=2, column=0, sticky="nsew")
        viewport.columnconfigure(0, weight=1)
        viewport.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(viewport, background=BACKGROUND, highlightthickness=0, borderwidth=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(viewport, orient="vertical", command=self.canvas.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.canvas.configure(yscrollcommand=scroll.set)
        self.card_grid = ttk.Frame(self.canvas)
        self.card_window = self.canvas.create_window((0, 0), window=self.card_grid, anchor="nw")
        self.card_grid.bind("<Configure>", lambda event: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", self._resize_cards)
        self.root.bind("<MouseWheel>", self._scroll_cards, add="+")
        self.empty = ttk.Label(
            self.card_grid, text="Keine Motoren sichtbar. Waveshare verbinden und nach Motoren suchen.",
            style="Muted.TLabel", padding=(14, 23), wraplength=480,
        )
        self.empty.grid(row=0, column=0, sticky="w")

        footer = ttk.Frame(frame)
        footer.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        footer.columnconfigure(0, weight=1)
        self.status_line = ttk.Label(footer, textvariable=self.status, style="Muted.TLabel", wraplength=920)
        self.status_line.grid(row=0, column=0, sticky="w")
        ttk.Label(footer, text="Stopp löst die Haltekraft.", style="Muted.TLabel").grid(row=1, column=0, sticky="w", pady=(4, 0))
        footer.bind("<Configure>", lambda event: self.status_line.configure(wraplength=event.width))

    def _resize_cards(self, event):
        self.canvas.itemconfigure(self.card_window, width=event.width)
        capacity = 2 if event.width >= 825 else 1
        if capacity != self.column_capacity:
            self.column_capacity = capacity
            self._layout_cards()

    def _scroll_cards(self, event):
        widget = self.root.winfo_containing(event.x_root, event.y_root)
        if isinstance(widget, ttk.Combobox) or not event.delta:
            return
        if widget and str(widget).startswith(str(self.canvas)):
            units = max(1, abs(event.delta) // 120)
            self.canvas.yview_scroll(-units if event.delta > 0 else units, "units")

    def _layout_cards(self):
        columns = min(self.column_capacity, max(1, len(self.visible)))
        self.card_grid.columnconfigure(0, weight=1, uniform="cards")
        self.card_grid.columnconfigure(1, weight=int(columns == 2), uniform="cards" if columns == 2 else "")
        if self.visible:
            self.empty.grid_remove()
        else:
            self.empty.grid()
        for motor_id, card in self.cards.items():
            if motor_id not in self.visible:
                card.grid_remove()
        for index, motor_id in enumerate(sorted(self.visible)):
            row, column = divmod(index, columns)
            gap = (0, 6) if columns == 2 and column == 0 else (6, 0) if columns == 2 else 0
            self.cards[motor_id].grid(row=row, column=column, sticky="nsew", padx=gap, pady=(0, 12))

    def _refresh_ports(self):
        try:
            self.port_names = enumerate_ports()
        except Exception as error:
            self._status(f"Anschlüsse konnten nicht gelesen werden. {error}", error=True)
            return
        self.port_box.configure(values=self.port_names)
        if self.port_names and self.port.get() not in self.port_names:
            self.port.set("COM7" if "COM7" in self.port_names else self.port_names[0])
        if not self.port_names:
            self._status("Kein COM-Anschluss gefunden. Waveshare per USB verbinden und Anschlüsse aktualisieren.")

    def _status(self, message, *, error=False):
        if self.fault_latched and not error:
            return
        self.fault_latched = error
        self.status.set(message)
        self.status_line.configure(foreground=HOT if error else MUTED)

    def _selected_connection(self):
        return self.port.get().strip().upper(), int(self.baud.get())

    def _port_changed(self, *_):
        if self.connection and self.connection != self._selected_connection():
            self._status("Motoren suchen, um den neuen Anschluss oder die Baudrate zu übernehmen.")
        self._sync_controls()

    def _run(self, action, *args, status=None):
        motor_id = args[0] if action in TARGETED else None
        if motor_id is not None:
            self.cards[motor_id].show_message(status or "", new_command=True)
        else:
            self.fault_latched = False
            if status:
                self._status(status)
        self.pending.add((action, motor_id))
        self.worker.submit(action, *args)
        self._sync_controls()

    def _scan(self):
        if self.active or self.pending:
            return
        port, baud = self._selected_connection()
        if not port:
            self._refresh_ports()
            self._status("USB-Anschluss zuerst auswählen.", error=True)
            return
        self._run("scan", port, baud, status=f"Suche nach IDs 0–253 an {port} bei {baud:,} Baud …")

    def _busy(self, motor_id):
        return motor_id in self.active or ("move", motor_id) in self.pending

    def _route_ready(self, card):
        return (not self.closing and card.motor_id in self.online and not card.stale
                and self.connection == self._selected_connection())

    def _can_control(self, card):
        motor_id = card.motor_id
        blocked = any(action not in {"move", "stop"} or target == motor_id for action, target in self.pending)
        return (self._route_ready(card) and card.armed.get() and not blocked and not self._busy(motor_id)
                and not reports_motion(card.motor))

    def _can_move(self, card):
        motor = card.motor
        limit = motor.temperature_limit
        overheated = limit is not None and motor.temperature >= limit
        return (self._can_control(card) and motor.model == ST3215 and motor.mode in {0, 3}
                and not motor.status and not overheated)

    def _sync_controls(self):
        scanning = ("scan", None) in self.pending
        setup = not self.closing and not self.pending and not self.active
        for control in (self.port_box, self.refresh_button, self.scan_button):
            control.configure(state="normal" if setup else "disabled")
        self.baud_box.configure(state="readonly" if setup else "disabled")
        global_stop = (self.connection is not None or scanning) and not self.closing and ("stop_all", None) not in self.pending
        self.stop_all_button.configure(state="normal" if global_stop else "disabled")
        for motor_id in self.visible:
            card = self.cards[motor_id]
            armed = card.armed.get()
            arm_allowed = (not self.closing and not self._busy(motor_id)
                           and (armed or (self._route_ready(card) and not scanning)))
            movement = self._can_move(card)
            stop = global_stop and ("stop", motor_id) not in self.pending
            configure = setup and self._can_control(card) and not card.motor.status
            for control in (card.amount_box, card.rpm_box, card.move_button):
                control.configure(state="normal" if movement else "disabled")
            card.kind_box.configure(state="readonly" if movement else "disabled")
            card.hold_box.configure(state="normal" if movement and card.motor.mode == 0 else "disabled")
            card.arm_button.configure(state="normal" if arm_allowed else "disabled")
            card.stop_button.configure(state="normal" if stop else "disabled")
            card.mode_button.configure(state="normal" if configure and card.motor.model == ST3215 else "disabled")
            card.id_button.configure(state="normal" if configure and self.online == {motor_id} else "disabled")
        count_online = len(self.online)
        if count_online:
            armed = sum(self.cards[motor_id].armed.get() for motor_id in self.online)
            motors = "1 Motor" if count_online == 1 else f"{count_online} Motoren"
            self.summary.set(f"{motors} · {armed} freigegeben")
        else:
            self.summary.set("Keine Motoren verbunden")

    def toggle_arm(self, card):
        if card.armed.get():
            if not self._route_ready(card) or ("scan", None) in self.pending:
                card.armed.set(False)
        elif self._busy(card.motor_id):
            card.armed.set(True)
        else:
            self._cancel_move(card.motor_id)
        self._sync_controls()

    def move(self, card):
        if not self._can_move(card):
            return
        try:
            amount = float(card.amount.get().strip().replace(",", "."))
            rpm = float(card.rpm.get().strip().replace(",", "."))
            if not isfinite(amount) or not isfinite(rpm) or not 0 < rpm <= MAX_RPM:
                raise ValueError
        except ValueError:
            card.show_message(f"Bewegungswert und Drehzahl über 0 bis {MAX_RPM} U/min eingeben.", error=True)
            return
        canceled = Event()
        motor_id = card.motor_id
        self.pending_moves[motor_id] = canceled
        self._run("move", motor_id, MOVE_TYPES[card.kind.get()], amount, rpm,
                  card.hold.get() and card.motor.mode == 0, canceled, status="Bewegung angefordert …")

    def _cancel_move(self, motor_id):
        event = self.pending_moves.get(motor_id)
        if event is not None:
            event.set()

    def stop(self, card):
        motor_id = card.motor_id
        if self.closing or self.connection is None or ("stop", motor_id) in self.pending:
            return
        self._cancel_move(motor_id)
        self._run("stop", motor_id, status="Stopp angefordert …")

    def _stop_all(self):
        if self.closing or ("stop_all", None) in self.pending:
            return
        for event in self.pending_moves.values():
            event.set()
        for motor_id in self.visible:
            self.cards[motor_id].show_message("Stopp angefordert …", new_command=True)
        self._run("stop_all", status="Alle Motoren stoppen …")

    def change_id(self, card):
        if self.pending or self.active or not self._can_control(card) or self.online != {card.motor_id}:
            return
        if not messagebox.askokcancel(
            "Servo einzeln anschließen",
            "Vor einer ID-Änderung den Bus ausschalten und alle anderen Servos abstecken. "
            "Jeder Servo braucht eine eindeutige Bus-ID.\n\n"
            "Nur fortfahren, wenn dieser Servo allein angeschlossen ist.", parent=self.root,
        ):
            return
        motor_id = card.motor_id
        new_id = simpledialog.askinteger("Bus-ID ändern", f"Neue ID für Motor {motor_id} (0–253)",
                                         minvalue=0, maxvalue=253, parent=self.root)
        if new_id is not None and new_id != motor_id and self._can_control(card):
            self._run("change_id", motor_id, new_id, status=f"Bus-ID wird auf {new_id} geändert …")

    def change_mode(self, card, mode):
        if self.pending or self.active or not self._can_control(card) or mode == card.motor.mode:
            return
        if mode == 3:
            detail = "Nur für ein unbelastetes Rad oder eine frei drehende Welle mit unbegrenztem Weg verwenden."
        else:
            detail = "Die zuletzt in dieser Verbindung gespeicherten Winkelgrenzen werden wiederhergestellt, sofern vorhanden."
        if messagebox.askokcancel(
            "Motormodus ändern",
            f"Motor {card.motor_id} auf {MODE_NAMES[mode]} stellen? Die Änderung wird am Servo gespeichert "
            f"und löst die Haltekraft.\n\n{detail}", parent=self.root,
        ) and self._can_control(card):
            self._run("set_mode", card.motor_id, mode, status="Motormodus wird geändert …")

    def _show_scan_result(self, motors, connection, stale_ids):
        if connection != self.connection:
            for motor_id in self.visible:
                self.cards[motor_id].armed.set(False)
            self.visible.clear()
        self.connection = connection
        seen = {motor.id for motor in motors}
        self.online = seen - stale_ids
        self.visible.update(seen)
        for motor in motors:
            if motor.id not in self.cards:
                self.cards[motor.id] = MotorCard(self.card_grid, self, motor)
            self.cards[motor.id].update_motor(motor, stale=motor.id in stale_ids)
        for motor_id in self.visible - self.online:
            card = self.cards[motor_id]
            card.armed.set(False)
            card.update_motor(card.motor, stale=True)
        self._layout_cards()

    def _show_id_change(self, old, motor):
        self.cards[old].armed.set(False)
        self.visible.discard(old)
        self._show_scan_result([motor], self.connection, set())

    def _drain_events(self):
        updated = False
        while True:
            try:
                event, args = self.worker.events.get_nowait()
            except Empty:
                break
            updated = True
            match event:
                case "motor":
                    motor = args[0]
                    if motor.id in self.visible:
                        self.online.add(motor.id)
                        self.cards[motor.id].update_motor(motor, active=motor.id in self.active)
                case "status" | "error":
                    message, *target = args
                    error = event == "error"
                    motor_id = target[0] if target else None
                    if motor_id in self.cards:
                        self.cards[motor_id].show_message(message, error=error)
                    else:
                        self._status(message, error=error)
                    if self.closing and error:
                        messagebox.showerror("Motorsteuerung beenden", message, parent=self.root)
                case "active":
                    changed = self.active ^ args[0]
                    self.active = args[0]
                    for motor_id in changed & self.visible:
                        card = self.cards[motor_id]
                        card.update_motor(card.motor, stale=card.stale, active=motor_id in self.active)
                case "offline":
                    motor_id = args[0]
                    if motor_id in self.visible:
                        self.online.discard(motor_id)
                        card = self.cards[motor_id]
                        card.update_motor(card.motor, stale=True)
                        card.armed.set(False)
                        self._cancel_move(motor_id)
                case "scan_result":
                    self._show_scan_result(*args)
                case "id_changed":
                    self._show_id_change(*args)
                case "done":
                    action, motor_id = args
                    self.pending.discard((action, motor_id))
                    if action == "move":
                        self.pending_moves.pop(motor_id, None)
                    if action == "close":
                        self.root.destroy()
                        return
        if updated:
            self._sync_controls()
        self.root.after(70, self._drain_events)

    def _close(self):
        if not self.closing:
            self.closing = True
            for event in self.pending_moves.values():
                event.set()
            self._run("close")


if __name__ == "__main__":
    window = tk.Tk()
    MotorControl(window)
    window.mainloop()
