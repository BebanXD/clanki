"""Read and adjust the current PipeWire playback sink without changing its mute state."""

import math
import os
import re
import subprocess
import threading
import time


DEFAULT_SINK = "@DEFAULT_AUDIO_SINK@"
QUERY_TIMEOUT = 1.0
CACHE_SECONDS = 4.5
UNAVAILABLE = "Die Ausgabelautstärke ist derzeit nicht verfügbar."
_VOLUME = re.compile(rb"Volume:[ \t]+([0-9]+(?:\.[0-9]+)?)([ \t]+\[MUTED\])?")


def _wpctl(command, *args):
    try:
        result = subprocess.run(
            ["wpctl", command, DEFAULT_SINK, *args],
            capture_output=True,
            check=True,
            timeout=QUERY_TIMEOUT,
            env={**os.environ, "LC_ALL": "C"},
        )
    except (OSError, subprocess.SubprocessError):
        raise RuntimeError(UNAVAILABLE) from None
    return result.stdout


def _read_volume():
    match = _VOLUME.fullmatch(_wpctl("get-volume").strip())
    if not match:
        raise RuntimeError(UNAVAILABLE)
    ratio = float(match[1])
    if not math.isfinite(ratio):
        raise RuntimeError(UNAVAILABLE)
    return {"percent": round(100 * min(1.0, ratio)), "muted": match[2] is not None}


class OutputVolume:
    """Share recent reads and serialize changes to the current audio output."""

    def __init__(self, *, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._cached = None
        self._expires = -math.inf

    def snapshot(self):
        with self._lock:
            if self._clock() >= self._expires:
                self._refresh()
            if self._cached is None:
                raise RuntimeError(UNAVAILABLE)
            return self._cached.copy()

    def set_percent(self, value):
        if type(value) is not int or not 0 <= value <= 100:
            raise ValueError("Die Lautstärke muss eine ganze Zahl zwischen 0 und 100 sein.")
        with self._lock:
            self._cached = None
            self._expires = -math.inf
            _wpctl("set-volume", f"{value}%", "--limit", "1.0")
            self._refresh()
            return self._cached.copy()

    def _refresh(self):
        self._cached = None
        try:
            self._cached = _read_volume()
        finally:
            self._expires = self._clock() + CACHE_SECONDS
