from pathlib import Path
import unittest
from unittest.mock import patch

from ram import LinuxRam, MIB, RamProfile


class RamTests(unittest.TestCase):
    def test_proc_units_and_tightest_visible_cgroup(self):
        proc, cgroups = Path("proc"), Path("sys/fs/cgroup")
        files = {
            proc / "self/cgroup": "0::/job/worker\n",
            proc / "self/status": "VmRSS:\t131072 kB\nVmHWM:\t262144 kB\n",
            proc / "meminfo": "MemAvailable:\t524288 kB\n",
            cgroups / "job/worker/memory.max": "max\n",
            cgroups / "job/memory.max": str(512 * MIB),
            cgroups / "job/memory.current": str(384 * MIB),
            cgroups / "memory.max": str(1024 * MIB),
            cgroups / "memory.current": str(512 * MIB),
        }
        with patch("ram.read_text", side_effect=lambda p: files.get(p, "")):
            sample = LinuxRam(proc, cgroups).read()
        self.assertEqual(sample, dict(rss=128 * MIB, peak=256 * MIB,
                                      host_available=512 * MIB, cgroup_available=128 * MIB))

    def test_legacy_cgroup_at_visible_mount_root(self):
        proc, cgroups = Path("proc"), Path("sys/fs/cgroup")
        files = {
            proc / "self/cgroup": "4:cpu:/job\n5:memory:/job\n",
            cgroups / "memory/memory.limit_in_bytes": str(1024 * MIB),
            cgroups / "memory/memory.usage_in_bytes": str(768 * MIB),
        }
        with patch("ram.read_text", side_effect=lambda p: files.get(p, "")):
            self.assertEqual(LinuxRam(proc, cgroups).read()["cgroup_available"], 256 * MIB)

    def test_capacity_requires_growth_measurements_and_reserves_export(self):
        memory = dict(rss=100 * MIB, peak=105 * MIB,
                      host_available=256 * MIB, cgroup_available=64 * MIB)
        profile = RamProfile(128, lambda: memory)
        self.assertIsNone(profile.sample(0)["estimated_total_states"])
        memory["rss"] += 2 * MIB
        self.assertIsNone(profile.sample(512)["estimated_total_states"])
        memory["rss"] += MIB
        sample = profile.sample(1024)
        self.assertEqual(sample["rss_mib"], 103)
        self.assertEqual(sample["available_mib"], 64)
        self.assertEqual(sample["rss_bytes_per_state"], 4096)
        self.assertEqual(sample["export_min_mib"], 1024 * 1040 / MIB)
        self.assertEqual(sample["estimated_total_states"], 11_269)
        memory["cgroup_available"] = MIB
        self.assertIsNone(profile.sample(1024)["estimated_total_states"])

    def test_missing_memory_has_no_fabricated_projection(self):
        memory = dict(rss=None, peak=None, host_available=None, cgroup_available=None)
        profile = RamProfile(128, lambda: memory)
        profile.sample(0)
        for states in (512, 1024, 4096):
            sample = profile.sample(states)
            self.assertIsNone(sample["rss_mib"])
            self.assertIsNone(sample["available_mib"])
            self.assertIsNone(sample["estimated_total_states"])


if __name__ == "__main__":
    unittest.main()
