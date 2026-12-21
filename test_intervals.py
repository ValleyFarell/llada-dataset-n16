import importlib.util
from itertools import permutations, product
import math
import random
from pathlib import Path
import unittest
from uuid import uuid4
from unittest.mock import patch

from intervals import LOG_MARGIN, NEG_INF, PartialGraph, TailBounds, bits, logadd, run_trial, stratified_exits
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
        self.assertEqual(args.interval_search, "frontier")
        stratified = parse_args(["--n", "128", "--out", "smoke", "--interval-search", "stratified_residual"])
        self.assertEqual((stratified.interval_search, stratified.checkpoint_rows), ("stratified_residual", 512))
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

    def test_pilot_model_forward_shape_matches_generation(self):
        import sys
        from types import SimpleNamespace
        import torch
        from collect import MASK_ID, MASK_TOKEN, parse_args, prepare_model

        batch_sizes = []

        def forward(batch, logits_to_keep):
            batch_sizes.append(len(batch))
            return SimpleNamespace(logits=torch.zeros(len(batch), logits_to_keep, 3))

        model = SimpleNamespace(eval=lambda: forward)
        with patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.is_bf16_supported", return_value=True), \
             patch("torch.cuda.get_device_name", return_value="CPU test double"), \
             patch("collect.load_windows", return_value=[]), \
             patch.dict(sys.modules, {
                 "huggingface_hub": SimpleNamespace(snapshot_download=lambda *a, **k: "."),
                 "transformers": SimpleNamespace(
                     AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: SimpleNamespace(
                         get_added_vocab=lambda: {MASK_TOKEN: MASK_ID})),
                     AutoModel=SimpleNamespace(from_pretrained=lambda *a, **k: model)),
             }):
            args = parse_args(["--pilot", "--n", "3", "--batch-size", "2", "--out", "unused"])
            _, _, logits = prepare_model(args)
            self.assertEqual(logits(torch.zeros(2, 4, dtype=torch.long)).shape, (2, 3, 3))
            self.assertEqual(batch_sizes, [1, 1])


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

    def test_strata_cover_equal_mass_groups_without_linear_underflow(self):
        scores = [(state, -3000.0) for state in range(24)]
        total = -3000.0 + math.log(len(scores))
        for seed in range(20):
            selected = stratified_exits(iter(scores), total, 6, random.Random(seed))
            self.assertEqual([state // 4 for state in selected], list(range(6)))

    def test_stratified_boundary_and_repeated_heavy_exit(self):
        rng = random.Random(12)
        with patch.object(rng, "random", return_value=0.0):
            self.assertEqual(stratified_exits([(1, 0.), (2, 0.)], math.log(2), 2, rng), [1, 2])
        self.assertEqual(stratified_exits([(7, -3000.)], -3000., 4, rng), [7] * 4)

    def test_stratified_timeout_flushes_all_rows_from_partial_round(self):
        graph = PartialGraph(6)
        replay = PartialGraph(6)
        now = 0

        def query(masks):
            nonlocal now
            now += len(masks)
            rows = [[-math.log(2 * mask.bit_count())] * mask.bit_count() for mask in masks]
            replay.add_rows(masks, rows)
            return rows

        result = run_trial(graph, query, epsilon=0.1, max_states=63, seconds=17, batch_size=1,
                           checkpoint_rows=24, stratified_rng=random.Random(3), clock=lambda: now)
        self.assertEqual(result["phase"], "stratified_residual")
        self.assertEqual(result["stop_reason"], "time_limit")
        self.assertEqual(result["unique_states"], 17)
        lower, upper, _ = replay.assess(4)
        self.assertAlmostEqual(result["log_lower"], lower, places=12)
        self.assertAlmostEqual(result["log_upper"], upper, places=12)
        self.assertEqual(graph.frontier.keys(), replay.frontier.keys())
        for state, mass in replay.frontier.items():
            self.assertAlmostEqual(graph.frontier[state], mass, places=12)

    def test_stratified_completions_tighten_bounds_for_two_128_bit_paths(self):
        graph = PartialGraph(128)
        queried = []
        snapshots = []

        def query(masks):
            queried.extend(masks)
            return [[math.log(0.6)] + [NEG_INF] * 126 + [math.log(0.4)] if mask == graph.root else
                    [NEG_INF] * (mask.bit_count() - 1) + [math.log(0.5)] for mask in masks]

        result = run_trial(graph, query, epsilon=0.1, max_states=512, seconds=10, batch_size=2,
                           checkpoint_rows=128, stratified_rng=random.Random(42),
                           on_checkpoint=snapshots.append)
        self.assertEqual(len(queried), len(set(queried)))
        self.assertEqual(result["phase"], "stratified_residual")
        self.assertEqual(result["stop_reason"], "epsilon")
        exact = 127 * math.log(0.5)
        self.assertGreater(snapshots[0]["width_nats"], 0.1)
        for snapshot in snapshots:
            self.assertLessEqual(snapshot["log_lower"], exact)
            self.assertGreaterEqual(snapshot["log_upper"], exact)
        self.assertLessEqual(result["width_nats"], 0.1)

    def test_stratified_rounds_allow_partial_paths_without_exceeding_limits(self):
        graph = PartialGraph(6)
        snapshots = []

        def query(masks):
            return [[-math.log(2 * mask.bit_count())] * mask.bit_count() for mask in masks]

        result = run_trial(graph, query, epsilon=0.1, max_states=18, seconds=10, batch_size=2,
                           checkpoint_rows=3, stratified_rng=random.Random(42),
                           on_checkpoint=snapshots.append)
        self.assertEqual(result["stop_reason"], "state_limit")
        self.assertEqual(result["unique_states"], 18)
        exact = -6 * math.log(2)
        for before, after in zip(snapshots, snapshots[1:]):
            self.assertLessEqual(after["log_lower"], exact)
            self.assertGreaterEqual(after["log_upper"], exact)
            if after["phase"] == "stratified_residual":
                self.assertIn(after["unique_states"] - before["unique_states"], range(1, 4))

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
                                 False, False, keep_fp64=True, sampler_weights=True)
            packed = make_query(toy_forward, prefix, target, temperature, "cpu")(masks)
            for i, row in enumerate(packed):
                ref = (direct["logq"][i] + direct["logsel"][i])[~revealed[i]].tolist()
                self.assertEqual(len(row), len(ref))
                for a, b in zip(row, ref):
                    self.assertAlmostEqual(a, b, delta=1e-12)

    @unittest.skipUnless(COLLECTOR_AVAILABLE, "CPU PyTorch and collector dependencies required")
    def test_oracle_matches_every_proposal_including_ties_and_underflow(self):
        import torch

        logits = torch.tensor([[2., 1., 1.], [2., 1., 1.], [1., 3., -800.]], dtype=torch.float64)
        target = [0, 1, 2]
        masks = [7, 5, 2, 4]

        def toy_forward(sequences):
            return logits.expand(len(sequences), -1, -1)

        for temperature in (1.0, 0.7, 2.0):
            actual_rows = make_query(toy_forward, [0], target, temperature, "cpu")(masks)
            for mask, row in zip(masks, actual_rows):
                positions = [bit.bit_length() - 1 for bit in bits(mask)]
                p = logits[positions].softmax(-1).tolist()
                q = (logits[positions] / temperature).softmax(-1).tolist()
                q = [[value / math.fsum(weights) for value in weights] for weights in q]
                sums = [0.0] * len(positions)
                for draws in product(range(3), repeat=len(positions)):
                    winner = max(range(len(positions)), key=lambda j: (p[j][draws[j]], -j))
                    if draws[winner] == target[positions[winner]]:
                        sums[winner] += math.prod(q[j][token] for j, token in enumerate(draws))
                for expected, actual in zip(sums, row):
                    if expected == 0.0:
                        self.assertEqual(actual, NEG_INF)
                    else:
                        self.assertAlmostEqual(actual, math.log(expected), delta=1e-11)


if __name__ == "__main__":
    unittest.main()
