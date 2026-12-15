"""Linux host memory samples and a RAM-only projection for a single text."""

from collections import deque
import math
from pathlib import Path, PurePosixPath


MIB = 1 << 20
MIN_WINDOW_STATES = 512
GROWTH_WINDOWS = 8
HEADROOM_USE_FRACTION = 0.8


def read_text(path):
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def read_kib_fields(path, fields):
    values = {}
    for line in read_text(path).splitlines():
        name, _, data = line.partition(":")
        if name in fields:
            parts = data.split()
            if len(parts) == 2 and parts[1] == "kB" and parts[0].isdigit():
                values[name] = int(parts[0]) * 1024
    return values


def cgroup_files(proc, cgroups):
    """Find the job and visible ancestor counters at the standard Linux mounts."""
    for line in read_text(proc / "self" / "cgroup").splitlines():
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        _, controllers, group = fields
        if not controllers:
            root, limit, current = cgroups, "memory.max", "memory.current"
        elif "memory" in controllers.split(","):
            root = cgroups / "memory"
            limit, current = "memory.limit_in_bytes", "memory.usage_in_bytes"
        else:
            continue
        path = PurePosixPath(group)
        parts = path.parts[1:] if path.is_absolute() and ".." not in path.parts else ()
        # A container can expose its own group directly at the mount root.
        for depth in range(len(parts), -1, -1):
            directory = root.joinpath(*parts[:depth])
            yield directory / limit, directory / current


class LinuxRam:
    def __init__(self, proc=Path("/proc"), cgroups=Path("/sys/fs/cgroup")):
        self.proc = proc
        self.cgroup_files = tuple(cgroup_files(proc, cgroups))

    def read(self):
        process = read_kib_fields(self.proc / "self" / "status", {"VmRSS", "VmHWM"})
        host = read_kib_fields(self.proc / "meminfo", {"MemAvailable"})
        headrooms = []
        for limit_path, current_path in self.cgroup_files:
            limit = read_text(limit_path).strip()
            if not limit.isdigit() or int(limit) >= 1 << 60:
                # v2 says "max"; v1 uses a large sentinel for unlimited.
                continue
            current = read_text(current_path).strip()
            if current.isdigit():
                headrooms.append(max(0, int(limit) - int(current)))
        return dict(rss=process.get("VmRSS"), peak=process.get("VmHWM"),
                    host_available=host.get("MemAvailable"),
                    cgroup_available=min(headrooms, default=None))


def mib(value):
    return None if value is None else value / MIB


class RamProfile:
    """Estimate a state count from measured growth, leaving room for export."""

    def __init__(self, n, read_memory):
        self.read_memory = read_memory
        self.export_bytes_per_state = 8 * n + (n + 7) // 8
        self.start_rss = None
        self.anchor = None
        self.slopes = deque(maxlen=GROWTH_WINDOWS)

    def sample(self, states):
        ram = self.read_memory()
        rss = ram["rss"]
        if self.anchor is None and rss is not None:
            self.start_rss = rss
            self.anchor = (states, rss)
        elif self.anchor is not None and rss is not None:
            previous_states, previous_rss = self.anchor
            if states - previous_states >= MIN_WINDOW_STATES:
                self.slopes.append((rss - previous_rss) / (states - previous_states))
                self.anchor = (states, rss)

        measured_growth = max(self.slopes, default=0.0)
        growth = math.ceil(measured_growth) if len(self.slopes) >= 2 and measured_growth > 0 else None
        available = min((value for value in (ram["host_available"], ram["cgroup_available"])
                         if value is not None), default=None)
        export_bytes = states * self.export_bytes_per_state
        estimate = None
        if available is not None and growth is not None:
            spare = int(HEADROOM_USE_FRACTION * available) - export_bytes
            if spare >= 0:
                estimate = states + spare // (growth + self.export_bytes_per_state)
        return dict(rss_mib=mib(rss), rss_start_mib=mib(self.start_rss), process_peak_rss_mib=mib(ram["peak"]),
                    host_available_mib=mib(ram["host_available"]), cgroup_available_mib=mib(ram["cgroup_available"]),
                    available_mib=mib(available), export_min_mib=mib(export_bytes),
                    rss_bytes_per_state=growth, estimated_total_states=estimate)
