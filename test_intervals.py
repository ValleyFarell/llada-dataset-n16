import importlib.util
from itertools import permutations
import math
import random
from pathlib import Path
import unittest
from uuid import uuid4
from unittest.mock import patch

from intervals import LOG_MARGIN, NEG_INF, PartialGraph, TailBounds, bits, logadd, run_trial
from pilot import make_query, save_cache

COLLECTOR_AVAILABLE = all(importlib.util.find_spec(name) for name in ("torch", "filelock", "numpy"))


@unittest.skipUnless(COLLECTOR_AVAILABLE, "CPU PyTorch and collector dependencies required")
class CollectorEntryPointTests(unittest.TestCase):
    def test_existing_server_command_and_n128_pilot(self):
        from collect import main, parse_args

        old = parse_args(["--prompts", "100", "--out", "original"])
        self.assertEqual((old.n, old.split, old.seed, old.batch_size, old.gen_per_prompt),
                         (16, "train", 0, 32, 2))
        self.assertFalse(old.pilot)
        self.assertTrue(old.store_pair and old.store_extra)
        with patch("pilot.run") as run:
            main(["--n", "128", "--split", "heldout", "--seed", "1",
                  "--prompts", "2", "--out", "pilot-n128"])
        run.assert_called_once()
        args = run.call_args.args[0]
        self.assertEqual((args.n, args.prompts, args.gen_per_prompt, args.batch_size), (128, 2, 1, 2))
        self.assertEqual((args.epsilon, args.max_states, args.seconds_per_text), (0.1, 4096, 300.0))
        self.assertTrue(parse_args(["--pilot", "--n", "8", "--out", "smoke"]).pilot)

    def test_reference_preset_uses_2_to_17_states_and_allows_overrides(self):
        from collect import parse_args

        command = ["--n", "128", "--reference", "--out", "reference-n128"]
        args = parse_args(command)
        self.assertTrue(args.pilot)
        self.assertEqual((args.max_states, args.seconds_per_text, args.checkpoint_rows),
                         (131_072, 14_400, 512))
        shorter = parse_args(command + ["--max-states", "100", "--seconds-per-text", "60"])
        self.assertEqual((shorter.max_states, shorter.seconds_per_text), (100, 60))


class SparseIntervalTests(unittest.TestCase):
    def test_partial_caches_bracket_sum_over_orders(self):
        rng = random.Random(42)
        n = 5
        root = (1 << n) - 1
        rows = {}
        for state in range(1, root + 1):
            weights = [rng.random() for _ in bits(state)]
            factor = rng.uniform(0.1, 0.99) / sum(weights)
            rows[state] = tuple(math.log(w * factor) for w in weights)

        def exact(known):
            total = 0.0
            for order in permutations(bits(root)):
                state = root
                logp = 0.0
                for bit in order:
                    if state not in known:
                        break
                    logp += dict(zip(bits(state), rows[state]))[bit]
                    state ^= bit
                if state == 0:
                    total += math.exp(logp)
            return total

        true_logq = math.log(exact(rows))
        for order in [list(rows), list(reversed(rows)), rng.sample(list(rows), len(rows))]:
            graph = PartialGraph(n)
            prev_lower, prev_upper = NEG_INF, 0.0
            for start in range(0, len(order), 3):
                masks = order[start:start + 3]
                graph.add_rows(masks, [rows[mask] for mask in masks])
                lower, upper, _ = graph.assess(4)
                expected_lower = exact(graph.rows) * math.exp(-n * LOG_MARGIN)
                self.assertAlmostEqual(math.exp(lower), expected_lower, places=14)
                self.assertLessEqual(lower, true_logq)
                self.assertGreaterEqual(upper, true_logq)
                self.assertGreaterEqual(lower + 1e-12, prev_lower)
                self.assertLessEqual(upper - 1e-12, prev_upper)
                prev_lower, prev_upper = lower, upper
            self.assertAlmostEqual(lower, upper, places=8)
            self.assertFalse(graph.frontier)

    def test_tail_bounds_match_direct_pair_formula(self):
        root = 31
        rows = {1: (-3.0,), 2: (-1.0,), 4: (-0.5,), 8: (-2.0,),
                17: (-2.0, -3.0), 18: (-4.0, -5.0), 20: (-3.0, -2.0),
                24: (-2.0, -4.0), 6: (-3.5, -2.3)}
        tail = TailBounds(root, rows)

        def direct(mask):
            singles = list(bits(mask))
            last = {i: rows[i][0] - LOG_MARGIN if i in rows else 0.0 for i in singles}
            values = []
            for j, i in enumerate(singles):
                for k in singles[j + 1:]:
                    row = rows.get(i | k)
                    values.append(max(last[i], last[k]) if row is None else
                                  logadd(row[0] - LOG_MARGIN + last[k], row[1] - LOG_MARGIN + last[i]))
            return max(values) if values else last[mask]

        for mask in range(1, root + 1):
            self.assertAlmostEqual(tail.bound(mask), direct(mask), places=14)

    def test_128_bit_path_stays_finite_and_uses_each_state_once(self):
        seen = []

        def query(masks):
            seen.extend(masks)
            return [[NEG_INF] * (m.bit_count() - 1) + [-30.0] for m in masks]

        graph = PartialGraph(128)
        result = run_trial(graph, query, epsilon=0.1, max_states=4096, seconds=10,
                           batch_size=2, checkpoint_rows=16)
        self.assertEqual(seen, [(1 << n) - 1 for n in range(128, 0, -1)])
        self.assertEqual(result["unique_states"], 128)
        self.assertEqual(result["stop_reason"], "epsilon")
        self.assertLessEqual(result["log_lower"], -3840)
        self.assertGreaterEqual(result["log_upper"], -3840)
        self.assertFalse(graph.frontier)
        if importlib.util.find_spec("numpy"):
            import numpy as np
            path = Path(__file__).resolve().with_name(f"test-cache-{uuid4().hex}.npz")
            try:
                save_cache(path, graph)
                with np.load(path) as saved:
                    masks = [int.from_bytes(row.tobytes(), "little") for row in saved["remaining_mask_le"]]
                    self.assertEqual(masks, seen)
                    self.assertEqual(np.isfinite(saved["logk"]).sum(), 128)
                    self.assertEqual(saved["logk"][0, 127], -30)
            finally:
                path.unlink(missing_ok=True)
                path.with_suffix(".tmp").unlink(missing_ok=True)

    def test_limiting_resources_and_distinct_zero_mass(self):
        def flat(masks):
            return [[-math.log(2 * m.bit_count())] * m.bit_count() for m in masks]

        graph = PartialGraph(5)
        result = run_trial(graph, flat, epsilon=0.1, max_states=8, seconds=10,
                           batch_size=3, checkpoint_rows=8)
        self.assertEqual(len(graph.rows), result["unique_states"])
        self.assertEqual(result["unique_states"], 8)
        self.assertEqual(result["stop_reason"], "state_limit")
        now = 0.0

        def slow(masks):
            nonlocal now
            now += 1.1
            return flat(masks)

        timed = run_trial(PartialGraph(5), slow, epsilon=0.1, max_states=100, seconds=1,
                          batch_size=4, checkpoint_rows=8, clock=lambda: now)
        self.assertEqual(timed["unique_states"], 1)
        self.assertEqual(timed["stop_reason"], "time_limit")
        zero = run_trial(PartialGraph(4), lambda masks: [[NEG_INF] * m.bit_count() for m in masks],
                         epsilon=0.1, max_states=100, seconds=10, batch_size=2, checkpoint_rows=8)
        self.assertEqual(zero["stop_reason"], "zero_mass")
        self.assertFalse(zero["within_epsilon"])

    @unittest.skipUnless(COLLECTOR_AVAILABLE, "CPU PyTorch and collector dependencies required")
    def test_packed_gpu_oracle_layout_against_original_stats_on_cpu(self):
        import torch
        from collect import MASK_ID, batch_stats

        prefix, target = [0, 1], [1, 0, 2, 1] * 32
        masks = [(1 << 128) - 1, 1 << 127, (1 << 126) | (1 << 63), 5, 1]

        def toy_forward(sequences):
            base = torch.tensor([[2, 1, 1], [2, 1, 1], [1, 3, 0], [1, 0, 3]], dtype=torch.float64).repeat(32, 1)
            factors = 1 + (sequences.sum(1) % 4) / 4
            return base[None, :, :] * factors[:, None, None]

        sequences = [prefix + [MASK_ID if mask & (1 << i) else token for i, token in enumerate(target)]
                     for mask in masks]
        revealed = torch.tensor([[not mask & (1 << i) for i in range(len(target))] for mask in masks])
        for temperature in (1.0, 0.7):
            direct = batch_stats(toy_forward(torch.tensor(sequences)),
                                 torch.tensor([target] * len(masks)), revealed, temperature,
                                 False, False, keep_fp64=True)
            packed = make_query(toy_forward, prefix, target, temperature, "cpu")(masks)
            for i, row in enumerate(packed):
                ref = (direct["logq"][i] + direct["logsel"][i])[~revealed[i]].tolist()
                self.assertEqual(len(row), len(ref))
                for a, b in zip(row, ref):
                    self.assertAlmostEqual(a, b, delta=1e-12)


if __name__ == "__main__":
    unittest.main()
