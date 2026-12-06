# Clanki

Fahrender Werkstatt-Companion, gebaut in einem 47-h-Robotik-Hackathon: *„Hey Clanki, bring mir die Ratsche“* → Clanki greift das Werkzeug vom Tisch, fährt zu dir, hebt den Tisch und reicht es dir.

Sprache → Ablaufsteuerung → Roboter. Bis die Hardware da ist, läuft alles gegen `FakeRobot` in einer 2D-Simulation.
Hardware: Raspberry Pi 5 + AI HAT+ (Hailo-8), 2 × 120°-Kamera, LiDAR, Waveshare RoArm-M2. Warum was so ist: [`docs/entscheidungen.md`](docs/entscheidungen.md).

## Loslegen

```
# uv installieren: https://docs.astral.sh/uv/  (Linux zusätzlich: portaudio für PyAudio)
uv run brain.py            # Selbsttest Ablaufsteuerung
uv run sim.py              # Simulation, Steuerung per Tastatur
```

| Datei | Inhalt |
|---|---|
| `robot.py` | `Robot`-Schnittstelle (Vertrag fürs Team) + `FakeRobot` |
| `brain.py` | Zustandsautomat; `uv run brain.py` = Selbsttest |
| `sim.py` | 2D-Fenster; `uv run sim.py` (Tastatur), `--voice`, `--cam SRC` (echte Tischerkennung) |
| `voice.py` | Wake-Word + ElevenLabs-Agent mit Client-Tools; `uv run voice.py` = Selbsttest ohne ElevenLabs |
| `setup_agent.py` | legt den ElevenLabs-Agenten per API an |
| `vision.py` | Person (YOLOE), Live-Ansicht, Tisch-Kalibrierung; `uv run vision.py test` |
| `table.py` | Werkzeuge: OpenCV trennt sie vom hellen Tisch, DINOv2 erkennt sie an angelernten Vorlagen |
| `lidar.py` | RPLIDAR C1 → Robot-Scan (72 Sektoren, 0 = vorn, links +); `uv run lidar.py` = Live-Abstände |
| `real_robot.py` | echter Roboter: LiDAR, Kameras; Fahrbasis/Tisch/Arm noch Platzhalter |
| `slam.py` | Selbstortung nur mit dem LiDAR: Rasterkarte + eigene Position; `uv run slam.py test` (simulierter Raum) |
| `base.py` | Fahrbasis: zwei STS3215-Bus-Servos als Antriebsräder (Radmodus, Notbremse ohne Befehl); `uv run base.py test` = Selbsttest |
| `roarm.py` | Waveshare RoArm-M2 per USB (JSON, Befehle aus dem Firmware-Quelltext); `uv run roarm.py` = Arm suchen + Position |
| `run.py` | Clanki auf dem Pi: `uv run run.py` (Tippbefehle) oder `--voice` |

Wer Fahrbasis/Tisch/Arm baut, implementiert nur die Methoden aus `Robot` in `robot.py`.

## ElevenLabs-Agent einrichten

Key holen (meldet dich im Browser an und schreibt ihn nach `.env`), dann Agent anlegen:

```
npx -y @elevenlabs/cli@latest onboard init   # API-Key -> .env
uv run setup_agent.py                         # legt den Agenten an, hängt ELEVENLABS_AGENT_ID an .env
uv run sim.py --voice
```

`voice.py` und `setup_agent.py` lesen `.env` selbst.
Prompt und Tools stehen in `setup_agent.py`.

Wake-Word „hey clanki“ (`models/hey_clanki.onnx`), Leertaste geht auch. Anderes Modell per `CLANKI_WAKEWORD=/pfad/modell.onnx`.

Linux braucht für PyAudio `portaudio` (Arch: `sudo pacman -S portaudio`).

## Auf dem Raspberry Pi 5 + AI HAT+

Raspberry Pi OS 64-bit (Trixie), `sudo apt install hailo-all portaudio19-dev pipewire-alsa` (ohne pipewire-alsa sieht PyAudio weder Mikro noch Bluetooth-Lautsprecher), dann:

```
git clone https://github.com/K-Lorenz/clanki && cd clanki
uv venv --python /usr/bin/python3 --system-site-packages   # Hailo + picamera2 kommen aus apt
UV_PYTHON=/usr/bin/python3 uv sync
```

Clanki komplett starten (Sprache, Stream unter `http://<pi>:8080`, Vollbild am Monitor):

```
CLANKI_TABLE_CAM=0 uv run run.py --voice --http 8080 --full
```

Autostart beim Hochfahren (startet nach Absturz neu): `deploy/install-autostart.sh`.
Anhalten, z. B. für Tests von Hand: `systemctl --user stop clanki`; mitlesen: `journalctl --user -u clanki -f`.
Geräte-Einstellungen (Kameras, Lautsprecher) in `~/.config/clanki.env`.

Im Stream: „Clanki ansprechen“ (statt Wake-Word), „Kalibrierung starten“ (Kamera gegen LiDAR), „Werkzeuge anlernen“.
Netzteil: offizielles 27-W-Pi-5-Netzteil oder Step-Down 5,1 V/≥5 A; Powerbanks/Hubs (5 V/3 A) führen unter Last zu Abstürzen.
PCIe auf Gen 2 lassen (`dtparam=pciex1_gen=2`), mit Gen 3 fiel der Hailo aus.

Die Personenerkennung nutzt dort automatisch den Hailo-8 (`yolov8s_h8.hef`, ~11 ms/Bild), die Werkzeugerkennung läuft auf der CPU (~1–2 s, nur auf Anfrage).

### Zielperson wählen und fahren

Nach dem Einschalten wartet Clanki auf einen Auftrag. Auf der Seite „Fahren“ (`http://<pi>:8080/drive`) zuerst die **Zielperson** wählen. „Weiße Kappe“ ist voreingestellt. „Alle Personen“ erlaubt die Auswahl einer Person unabhängig vom Kopfmerkmal, „Rote Haare (Test)“ sucht nach roten Haaren. **Komm her** fährt einmal zur erfassten Position der Zielperson. **Folgen** fährt ihr fortlaufend nach. Auch „Bring mir …“ verwendet die gewählte Zielperson. Die Auswahl gilt für Browser, Tippbefehle und Sprache.

Auf der Fahrseite gelten **Tempo** (0,05–0,30 m/s, anfangs 0,15 m/s) und **maximaler Suchwinkel** (0–180°, anfangs 180°) für alle Zielauswahlen, auch bei „Komm her“ und „Bring mir …“. Das Steuerkreuz nutzt dasselbe Tempo. Der **Stoppabstand beim Folgen** (0,6–3,0 m, anfangs 1,5 m) legt den Abstand für die kontinuierliche Verfolgung fest. Clanki bremst bereits 60 cm vor diesem Abstand ab. Für „Komm her“ und die Werkzeugübergabe gilt weiterhin ein eigener Ankunftsabstand von 0,75 m. Änderungen gelten im laufenden Betrieb auch für andere geöffnete Fahrseiten.

Die **Abstandstoleranz** unter dem Stoppabstand bestimmt, wie weit die Person beim **Folgen** näher kommen oder sich entfernen kann, während beide Räder stillstehen. Einstellbar sind ±5 bis ±50 cm. Bei den Startwerten von 1,50 m und ±20 cm hält Clanki zwischen 1,30 und 1,70 m, auch wenn die sichtbare Person seitlich im Bild steht. Weiter weg fährt er wieder auf sie zu. Steht die Person näher, setzt er mit höchstens dem halben eingestellten Tempo gerade zurück, bis er wieder im Ruhebereich ist. Ein Hindernis hinter ihm lässt ihn früher bremsen und anhalten. Fehlen aktuelle LiDAR-Messungen im Rückraum, bleibt er stehen. Verliert er die Zielperson, endet die Rückfahrt und die gerichtete Suche übernimmt.

Mit **Erkennungsrate** direkt neben **Tempo** stellst du ein, wie viele neue Bilder der Frontkamera Clanki pro Sekunde höchstens auswertet. Der Regler reicht von 2 bis 8 Bildern/s und startet bei 3. Er gilt für alle Zielpersonen und Aufträge. Bei 2 Bildern/s liegen mindestens 0,5 Sekunden zwischen zwei Auswertungen. Das spart Rechenarbeit, schnell bewegte Personen können sich zwischen den Bildern aber weiter bewegen. LiDAR und Fahrsteuerung behalten ihren eigenen Takt.

| Tippbefehl | Sprachbefehl |
|---|---|
| `come` | „Komm her.“ |
| `follow` oder `folge mir` | „Folge mir.“ (gewählte Zielperson) |
| `follow person` | „Folge einer Person ohne bestimmtes Merkmal.“ |
| `follow white_cap` | „Folge der Person mit der weißen Kappe.“ |
| `follow red_hair` | „Folge der Person mit roten Haaren.“ |
| `stop` | „Stopp!“ |

Nach Übernahme der Änderungen den laufenden Pi-Dienst mit `systemctl --user restart clanki` neu starten. Wer Sprache nutzt, führt vorher einmal `uv run setup_agent.py` aus, damit der ElevenLabs-Agent den neuen Auftrag kennt.

Für den ersten Fahrtest den Arm in Ruhepose bringen und in einer freien Fläche vor die Vorderkamera treten. „Folgen“ wählen, ein paar Schritte zurückgehen und stehen bleiben. Mit den Startwerten soll Clanki mit höchstens 0,15 m/s nachfahren und beim Eintritt in den Ruhebereich um 1,50 m anhalten.

Steht die Person weiter weg als der Ruhebereich und gerät ihr Kopf ins äußere Viertel des Bilds, dreht Clanki sich bei freiem Platz auf der Stelle mit. Sobald der Kopf wieder im mittleren Viertel liegt, kann er weiterfahren. Bei einer mittig sichtbaren Person und freiem Weg geradeaus gleicht er kleine Richtungsabweichungen bis zu einem LiDAR-Sektor (5°) durch Geradeausfahren aus.

Zum Testen der Suche mit der Kappe links oder rechts aus dem Bild gehen. Clanki hält drei Sekunden an und dreht sich dann auf der Stelle zur zuletzt gesehenen Seite. Der eingestellte Suchwinkel begrenzt die Drehung. Bei 0° bleibt Clanki stehen. Sobald er die Person wieder zuordnen kann, folgt er ihr weiter. Bei mehreren möglichen Zielen, fehlenden aktuellen Kamerabildern oder ungenügendem Platz laut LiDAR bleibt er stehen. Ein veralteter LiDAR-Scan sperrt die Bewegung ebenfalls. „Stopp“ beendet das Folgen auch während der Suche.

Ohne erste Sichtung beginnt die Suche links. Die Steuerung schätzt den gedrehten Winkel aus Drehbefehl und Zeit. Nach Ausschöpfen des Winkels wartet „Folgen“ im Stand. „Komm her“ und „Bring mir …“ brechen bei unklarer Zuordnung, erreichtem Suchwinkel oder nach 15 Sekunden ohne bestätigte Sichtung ab. Die Kamera gleicht die letzte Position und die Farbe der Kleidung am Oberkörper ab. Bei ähnlich gekleideten Personen an derselben Stelle kann die Zuordnung irren. Vor dem Ausstrecken des Arms muss die Zielperson erneut in Reichweite bestätigt sein.

Clanki vergleicht die Helligkeit der Kappe mit ihrer Umgebung. Ist die Kappe kurz im Schatten, reicht nach einem klaren Treffer auch ein schwächerer Hinweis am Kopf derselben Person. Dafür muss die Kamera den Körper weiterhin eindeutig im aktuellen Bild erkennen. Ähnlich gefärbte Kopfbedeckungen können ebenfalls passen. Nach einer Unterbrechung kann auch eine andere Person mit demselben Merkmal zum Ziel werden.

In der Simulation (`uv run sim.py`) startet **A** das Folgen einer Person mit beliebigem Kopfmerkmal, **F** wählt die weiße Kappe und **G** rote Haare. **C** fährt einmal zur erfassten Position der ausgewählten Person. Mit **M** wechselt die sichtbare Person das Merkmal. Die Person lässt sich mit gedrückter linker Maustaste bewegen, **S** stoppt den Versuch.

Ohne Hardware prüfen `uv run python -m unittest discover -s tests` die Erkennung und die Befehle. `uv run brain.py` simuliert das Anfahren, Abstandhalten und Anhalten.

## Vision

```
uv run vision.py                     # Webcam 0
uv run vision.py --cam 2             # andere Kamera
uv run vision.py --cam pi0           # Pi-Kameramodul (pi0/pi1)
uv run vision.py --cam 'udp://0.0.0.0:5000?overrun_nonfatal=1&fifo_size=500000'   # Stream von woanders
uv run vision.py --image foto.jpg
uv run vision.py calib               # 4 Marken auf dem Tisch anklicken -> calib.json
```

Werkzeuge anlernen: Fotos mit `s` im Live-Fenster machen (Werkzeuge jedes Mal anders hinlegen), dann
`uv run vision.py teach snaps/*.jpg` und je Werkzeug hineinklicken (`c` = nicht im Bild). Vorlagen landen in
`models/tool-refs.npz` und werden ergänzt. Voraussetzung: heller, ruhiger Tisch, Werkzeuge berühren sich nicht
und liegen nicht am Bildrand. Knöpfe oben in `table.py` (`DARK_DIFF`, `SAT_MIN`, `MIN_SIM` …).
Kalibrierknöpfe Person: `PERSON_CONF`, `CAM_HFOV`, `PERSON_K`; Tisch: `TABLE_MARKS` (Lage der 4 Marken in Arm-Koordinaten, nachmessen!).

Webcam eines anderen Rechners übers Netz schicken (Empfänger: `--cam 'udp://[::]:5000?overrun_nonfatal=1&fifo_size=500000'`):

```
ffmpeg -f v4l2 -video_size 1280x720 -i /dev/video0 -c:v libx264 -preset ultrafast -tune zerolatency -g 15 -f mpegts udp://<ziel>:5000
```
