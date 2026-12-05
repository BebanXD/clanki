#!/bin/sh
# Clanki-Autostart auf dem Pi einrichten (als normaler Benutzer, ohne sudo).
#   deploy/install-autostart.sh          einrichten und starten
#   systemctl --user stop clanki         anhalten (z. B. um Skripte von Hand zu starten)
#   systemctl --user disable clanki      Autostart aus
#   journalctl --user -u clanki -f       Ausgabe mitlesen
set -e
cd "$(dirname "$0")/.."
mkdir -p ~/.config/systemd/user
cp deploy/clanki.service ~/.config/systemd/user/clanki.service
if [ ! -f ~/.config/clanki.env ]; then
    speaker=$(bluetoothctl devices Paired 2>/dev/null | awk '/JBL|Speaker|Charge|Boom/{print $2; exit}')
    cat > ~/.config/clanki.env <<ENV
# Kamera-Quellen: pi0/pi1 = Flachbandkabel, USB per festem Namen /dev/v4l/by-id/… (Nummern /dev/videoN verschieben sich)
CLANKI_FRONT_CAM=pi0
CLANKI_TABLE_CAM=$(ls /dev/v4l/by-id/*-video-index0 2>/dev/null | head -1)
# Bluetooth-Lautsprecher (MAC), leer = keiner
CLANKI_SPEAKER=$speaker
# Bluetooth-Headset nur fürs Mikro (MAC), leer = keins; Profil headset-head-unit, Standardquellen per wpctl
CLANKI_HEADSET=
ENV
    echo "~/.config/clanki.env angelegt (Lautsprecher: ${speaker:-keiner})"
fi
systemctl --user daemon-reload
systemctl --user enable --now clanki
systemctl --user --no-pager status clanki | head -5
