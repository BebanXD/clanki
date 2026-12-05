"""Read Linux activity counters without inspecting command arguments or environment."""

from copy import deepcopy
from dataclasses import dataclass
from heapq import nlargest
from mmap import PAGESIZE
from pathlib import Path
import threading
import time


MIB = 1024 ** 2


@dataclass(frozen=True)
class _Process:
    name: str
    started: int
    ticks: int
    pages: int


def _cpu_ticks(proc_root):
    try:
        with (proc_root / "stat").open("rb") as stream:
            fields = stream.readline().split()
        if len(fields) < 5 or fields[0] != b"cpu":
            return None
        # The guest columns after steal are already included in user/nice.
        ticks = [int(field) for field in fields[1:9]]
        return sum(ticks), sum(ticks[3:5])
    except (OSError, ValueError):
        return None


def _memory(proc_root):
    amounts = {}
    wanted = {b"MemTotal", b"MemAvailable", b"MemFree", b"Cached", b"Buffers", b"SReclaimable", b"Shmem"}
    try:
        for line in (proc_root / "meminfo").read_bytes().splitlines():
            key, _, value = line.partition(b":")
            if key in wanted:
                amounts[key] = int(value.split()[0])
    except (OSError, ValueError, IndexError):
        pass
    total = amounts.get(b"MemTotal", 0)
    if total <= 0:
        return dict(percent=None, total_mib=None, used_mib=None, available_mib=None)

    available = amounts.get(b"MemAvailable")
    if available is None and b"MemFree" in amounts:
        reclaimable = (b"MemFree", b"Cached", b"Buffers", b"SReclaimable")
        available = sum(amounts.get(key, 0) for key in reclaimable) - amounts.get(b"Shmem", 0)
    if available is None:
        return dict(percent=None, total_mib=round(total / 1024, 1), used_mib=None, available_mib=None)
    available = min(total, max(0, available))
    used = total - available
    return dict(percent=round(100 * used / total, 1), total_mib=round(total / 1024, 1),
                used_mib=round(used / 1024, 1), available_mib=round(available / 1024, 1))


def _read_process(stat_path, pid):
    try:
        data = stat_path.read_bytes()
        left, right = data.index(b"("), data.rindex(b")")
        if right <= left or int(data[:left]) != pid:
            return None
        # comm can contain spaces and parentheses. The last ")" ends that field.
        name = data[left + 1:right].decode("utf-8", errors="replace")
        fields = data[right + 1:].split()
        return _Process(name, int(fields[19]), int(fields[11]) + int(fields[12]), int(fields[21]))
    except (OSError, ValueError, IndexError):
        return None


def _processes(proc_root):
    try:
        for entry in proc_root.iterdir():
            if entry.name.isascii() and entry.name.isdecimal():
                pid = int(entry.name)
                process = _read_process(entry / "stat", pid)
                if process is not None:
                    yield pid, process
    except OSError:
        return


def _percent(ticks, total):
    return min(100.0, max(0.0, 100 * ticks / total))


def _ranking(row):
    return (row["cpu_percent"] or 0, row["rss_mib"], -row["pid"])


class ProcessMonitor:
    """Return one shared snapshot per interval; percentages use all CPU cores."""

    def __init__(self, proc_root="/proc", *, interval=1.0, limit=12, clock=time.monotonic, page_size=None):
        self._proc_root = Path(proc_root)
        self._interval = interval
        self._limit = limit
        self._clock = clock
        self._page_size = page_size if page_size is not None else PAGESIZE
        self._lock = threading.Lock()
        self._cpu = None
        self._processes = {}
        self._cached = None
        self._sample_after = 0.0

    def snapshot(self):
        """Return JSON-ready system CPU, memory, and the busiest processes.

        CPU is None until a second valid sample. The process CPU field is also
        None for new processes, including when a PID has been reused.
        """
        with self._lock:
            if self._cached is None or self._clock() >= self._sample_after:
                self._cached = self._sample()
                self._sample_after = self._clock() + self._interval
            return deepcopy(self._cached)

    def _sample(self):
        cpu = _cpu_ticks(self._proc_root)
        processes = dict(_processes(self._proc_root))
        cpu_percent = None
        total_delta = 0
        if cpu is not None and self._cpu is not None:
            total_delta = cpu[0] - self._cpu[0]
            if total_delta > 0:
                idle_delta = cpu[1] - self._cpu[1]
                cpu_percent = round(_percent(total_delta - idle_delta, total_delta), 1)

        rows = []
        for pid, process in processes.items():
            previous = self._processes.get(pid)
            percent = None
            if (total_delta > 0 and previous is not None and previous.started == process.started
                    and previous.ticks <= process.ticks):
                percent = _percent(process.ticks - previous.ticks, total_delta)
            rss = max(0, process.pages) * self._page_size / MIB
            rows.append(dict(pid=pid, name=process.name, cpu_percent=percent, rss_mib=rss))

        top = nlargest(self._limit, rows, key=_ranking)
        for row in top:
            row["rss_mib"] = round(row["rss_mib"], 1)
            if row["cpu_percent"] is not None:
                row["cpu_percent"] = round(row["cpu_percent"], 1)

        self._cpu, self._processes = cpu, processes
        return dict(cpu_percent=cpu_percent, memory=_memory(self._proc_root), processes=top)
