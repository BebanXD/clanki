# RoArm-M2-S: Temperatur der Armservos

Die serienmäßige Firmware liest die Servotemperatur intern. Ihre serielle Antwort auf T105 enthält Position, Gelenkwinkel und Last. Für die Temperaturanzeige unterstützt Clanki die optionale Erweiterung in `roarm-m2-servo-temperatures.patch`. Ohne Erweiterung bleibt die Pi-Temperatur verfügbar, die Armwerte erscheinen als „— °C“. [Waveshare-Firmware](https://github.com/waveshareteam/roarm_m2/blob/c6ccc5bda2eb92df2f0850d3e63cc42b81557f4f/RoArm-M2_example/RoArm-M2_module.h#L543-L584)

Der Patch ist für Waveshares Revision `c6ccc5bda2eb92df2f0850d3e63cc42b81557f4f` vorgesehen. Er lässt sich in einem separaten Checkout des Firmwarequelltexts prüfen und anwenden. Clankis Installation verändert die Firmware auf dem Arm nicht.

```sh
git checkout c6ccc5bda2eb92df2f0850d3e63cc42b81557f4f
git apply --check /pfad/zu/clanki/firmware/roarm-m2-servo-temperatures.patch
git apply /pfad/zu/clanki/firmware/roarm-m2-servo-temperatures.patch
```

Für den lokalen Build empfiehlt Waveshare das ESP32 Dev Module mit der Partitionierung „Huge APP“ und aktiviertem PSRAM. [Waveshare-Buildanleitung](https://www.waveshare.com/wiki/RoArm-M2-S_Secondary_Development_Tool_Usage)

```sh
arduino-cli core update-index --additional-urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
arduino-cli core install esp32:esp32@3.0.7 --additional-urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
arduino-cli lib install "ArduinoJson@6.21.5" "Adafruit SSD1306@2.5.13" "SCServo@1.0.2"
arduino-cli compile --fqbn esp32:esp32:esp32:PartitionScheme=huge_app,PSRAM=enabled RoArm-M2_example
```

Diese Befehle kompilieren die Firmware auf dem Entwicklungsrechner. Ein angeschlossener Arm ist dafür nicht erforderlich.

Zur Abfrage sendet Clanki `{"T":105,"servo_temperatures":true}`. Die erweiterte T1051-Antwort enthält zusätzlich `servo_celsius`, ein Array mit fünf Messwerten in °C. Die Reihenfolge ist Sockel (11), Schulterantrieb (12), zweiter Schulterservo (13), Ellbogen (14) und Greifer (15). Für die Erweiterung wird der zweite Schulterservo eigens ausgelesen. Ein nicht erreichbarer Servo liefert `null`.

Alle geöffneten Webseiten teilen sich eine Abfrage je fünf Sekunden. Während eines Armauftrags kann die nächste reguläre Positionsabfrage die Temperatur mitlesen. Werte, die älter als 15 Sekunden sind, verschwinden aus der Anzeige.
