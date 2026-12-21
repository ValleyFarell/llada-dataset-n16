import contextlib
from io import StringIO
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from collect import main, parse_args
from convergence import read_json
from intervals import PartialGraph, trial_checkpoints


class ConvergenceTests(unittest.TestCase):
    def test_unlimited_mode_rejects_conflicting_limits(self):
        args = ["--until-converged", "--n", "128", "--out", "run"]
        options = parse_args(args)
        self.assertIsNone(options.max_states)
        self.assertIsNone(options.seconds_per_text)
        for extra in (["--reference"], ["--max-states", "4096"], ["--seconds-per-text", "300"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(StringIO()):
                parse_args(args + extra)

    def test_search_continues_past_both_pilot_limits(self):
        graph = PartialGraph(13)
        now = 0.0

        def query(masks):
            nonlocal now
            now += 1
            return [[-math.log(2 * m.bit_count())] * m.bit_count() for m in masks]

        checkpoints = list(trial_checkpoints(graph, query, epsilon=0.1, max_states=None, seconds=None,
                                             batch_size=2, checkpoint_rows=512, clock=lambda: now))
        final = checkpoints[-1]
        self.assertGreater(final["unique_states"], 4096)
        self.assertGreater(final["wall_seconds"], 300)
        self.assertEqual(final["stop_reason"], "epsilon")
        for row in checkpoints:
            self.assertLessEqual(row["log_lower"], -13 * math.log(2))
            self.assertGreaterEqual(row["log_upper"], -13 * math.log(2))

    def test_round_robin_and_resume_match_uninterrupted_run(self):
        args = ["--until-converged", "--n", "6", "--prompts", "2",
                "--interval-search", "stratified_residual", "--checkpoint-rows", "24"]
        windows = [([i], [1] * 6) for i in (0, 1)]
        order = []

        def oracle(model, prompt, target, temperature, device):
            def query(masks):
                order.append((prompt[0], target[0]))
                return [[-math.log(2 * m.bit_count())] * m.bit_count() for m in masks]
            return query

        def interrupt_after_rounds(output, summary, histories):
            if len(histories["000-corpus"]) == 3 and summary["status"] == "running":
                raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(StringIO()), \
                patch("convergence.prepare_model", return_value=(windows, "cpu", None)), \
                patch("convergence.sample_continuations", return_value=([[2] * 6], [list(range(6))])), \
                patch("convergence.make_query", side_effect=oracle), \
                patch("torch.cuda.get_device_name", return_value="CPU test"), \
                patch("torch.cuda.get_device_properties") as properties:
            properties.return_value.total_memory = 0
            first, resumed = Path(tmp) / "first", Path(tmp) / "resumed"
            with patch("convergence.render"):
                main(args + ["--out", str(first)])
            self.assertEqual(order[:24:6], [(0, 1), (0, 2), (1, 1), (1, 2)])
            expected_calls = len(order)
            order.clear()
            command = args + ["--out", str(resumed)]
            with patch("convergence.time.perf_counter", side_effect=iter(range(0, 100000, 31))), \
                    patch("convergence.render", side_effect=interrupt_after_rounds), self.assertRaises(KeyboardInterrupt):
                main(command)
            self.assertEqual(read_json(resumed / "summary.json")["status"], "stopped")
            # Simulate a crash after a committed chunk but before its trace update.
            (resumed / "000-corpus" / "trace.jsonl").write_text("{", encoding="utf-8")
            with self.assertRaises(ValueError):
                main(command + ["--resume", "--seed", "99"])
            main(command + ["--resume"])
            self.assertEqual(len(order), expected_calls)
            summary = read_json(resumed / "summary.json")
            self.assertEqual(summary["status"], "complete")
            self.assertEqual(summary["reached_epsilon_within_limits"], 4)
            for record in summary["results"]:
                name = record["text_id"]
                self.assertLessEqual(record["width_nats"], 0.1)
                self.assertEqual(record["stop_reason"], "epsilon")
                with np.load(first / name / "transitions.npz") as a, np.load(resumed / name / "transitions.npz") as b:
                    for key in ("remaining_mask_le", "logk"):
                        np.testing.assert_array_equal(a[key], b[key])
                lines = (resumed / name / "trace.jsonl").read_text(encoding="utf-8").splitlines()
                trace = [json.loads(line) for line in lines]
                self.assertEqual(len(trace), len(list((resumed / name / "rounds").glob("*.npz"))))
                for before, after in zip(trace, trace[1:]):
                    self.assertGreater(after["unique_states"], before["unique_states"])
                    self.assertGreater(after["wall_seconds"], before["wall_seconds"])
            page = (resumed / "progress" / "index.html").read_text(encoding="utf-8")
            self.assertIn("Цель достигнута", page)
            self.assertIn("data:image/png;base64,", page)
            self.assertTrue((resumed / "progress" / "width-vs-time.png").read_bytes().startswith(b"\x89PNG"))
            main(command + ["--resume"])
            self.assertEqual(len(order), expected_calls)


if __name__ == "__main__":
    unittest.main()
