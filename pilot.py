"""Time a budgeted interval estimate on a small, fixed iLLaDA sample."""

from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
from random import Random
import time

from intervals import LOG_MARGIN, PartialGraph, bits, run_trial
from ram import LinuxRam, RamProfile, mib


def make_query(response_logits, prompt, target, temperature, device):
    """Evaluate explicit masks and return logK only for their remaining positions."""
    import torch
    from collect import MASK_ID, batch_stats

    targets = torch.tensor(target, device=device)

    @torch.inference_mode()
    def query(masks):
        groups = {}
        sequences = []
        for index, mask in enumerate(masks):
            positions = [bit.bit_length() - 1 for bit in bits(mask)]
            response = list(target)
            for position in positions:
                response[position] = MASK_ID
            sequences.append(prompt + response)
            groups.setdefault(len(positions), []).append((index, positions))
        logits = response_logits(torch.tensor(sequences, device=device))
        rows = [None] * len(masks)
        for group in groups.values():
            indices, positions = zip(*group)
            gpu_indices = torch.tensor(indices, device=device)
            gpu_positions = torch.tensor(positions, device=device)
            # Restrict the FP64 softmax and sort to masked positions. The increasing
            # position order preserves the sampler's tie break.
            masked_logits = logits[gpu_indices[:, None], gpu_positions]
            true_tokens = targets[gpu_positions]
            stats = batch_stats(masked_logits, true_tokens, torch.zeros_like(true_tokens, dtype=torch.bool),
                                temperature, False, False, keep_fp64=True, sampler_weights=True)
            for index, logk in zip(indices, stats["logq"] + stats["logsel"]):
                rows[index] = logk.tolist()
        return rows

    return query


def save_cache(path, graph, *, states=None, **metadata):
    import numpy as np

    byte_width = (graph.n + 7) // 8
    if states is None:
        states = graph.rows
    masks = np.empty((len(states), byte_width), np.uint8)
    values = np.full((len(states), graph.n), -np.inf, np.float64)
    for index, mask in enumerate(states):
        masks[index] = list(mask.to_bytes(byte_width, "little"))
        positions = [bit.bit_length() - 1 for bit in bits(mask)]
        values[index, positions] = graph.rows[mask]
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, remaining_mask_le=masks, logk=values, **metadata)
    os.replace(tmp, path)


def finite_json(snapshot):
    # Keep JSON standard. The column determines the sign of a missing infinity.
    return {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in snapshot.items()}


def run_metadata(args, kind, extra_files=()):
    import numpy as np
    import torch
    from collect import CORPUS, CORPUS_REVISION, MASK_ID, MODEL, MODEL_REVISION

    code = Path(__file__).resolve().parent
    return dict(
        kind=kind, status="running",
        settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        model=MODEL, model_revision=MODEL_REVISION, corpus=CORPUS, corpus_revision=CORPUS_REVISION,
        mask_token_id=MASK_ID, log_margin=LOG_MARGIN, python=platform.python_version(),
        numpy=np.__version__, torch=torch.__version__, cuda=torch.version.cuda,
        code_sha256={name: sha256((code / name).read_bytes()).hexdigest()
                     for name in ("collect.py", "intervals.py", "pilot.py", "ram.py", *extra_files)},
        planned_texts=2 * args.prompts, results=[],
    )


def run(args):
    import torch
    from collect import MASK_ID, prepare_model, sample_continuations, write_json

    started = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=False)
    summary_path = args.out / "summary.json"
    summary = run_metadata(args, "interval_reference" if args.reference else "interval_timing_pilot")
    write_json(summary_path, summary)
    try:
        windows, device, response_logits = prepare_model(args)
        summary.update(device=torch.cuda.get_device_name(device),
                       device_memory_bytes=torch.cuda.get_device_properties(device).total_memory,
                       setup_seconds=time.perf_counter() - started)
        write_json(summary_path, summary)
        memory = LinuxRam()
        for prompt_id, (prompt, corpus) in enumerate(windows):
            target_started = time.perf_counter()
            seed = args.seed * 1_000_003 + prompt_id
            gen = torch.Generator(device=device).manual_seed(seed)
            generated, order = sample_continuations(response_logits, [prompt], args.n, 1,
                                                    args.temperature, gen, device)
            generation_seconds = time.perf_counter() - target_started
            for source, target in (("corpus", corpus), ("generated", generated[0])):
                if MASK_ID in target:
                    raise ValueError(f"Reserved mask in {source} target for prompt {prompt_id}")
                text_id = f"{prompt_id:03d}-{source}"
                directory = args.out / text_id
                directory.mkdir()
                target_seconds = generation_seconds if source == "generated" else 0.0
                write_json(directory / "text.json",
                           dict(prompt_id=prompt_id, source=source, prompt_ids=prompt, response_ids=target,
                                sampler_order=order[0] if source == "generated" else None,
                                generator_seed=seed if source == "generated" else None,
                                generation_seconds=target_seconds))
                print(f"{text_id}: interval search", flush=True)
                query = make_query(response_logits, prompt, target, args.temperature, device)
                torch.cuda.reset_peak_memory_stats(device)
                graph = PartialGraph(args.n)
                stratified_rng = None
                if args.interval_search == "stratified_residual":
                    stratified_rng = Random(2 * seed + (source == "generated"))
                ram_profile = RamProfile(args.n, memory.read)
                ram_profile.sample(0)
                try:
                    with (directory / "trace.jsonl").open("w", encoding="utf-8") as trace:
                        def record(snapshot):
                            snapshot["ram"] = ram_profile.sample(snapshot["unique_states"])
                            trace.write(json.dumps(finite_json(snapshot), allow_nan=False) + "\n")
                            trace.flush()

                        final = run_trial(graph, query, epsilon=args.epsilon, max_states=args.max_states,
                                          seconds=args.seconds_per_text, batch_size=args.batch_size,
                                          checkpoint_rows=args.checkpoint_rows, on_checkpoint=record,
                                          stratified_rng=stratified_rng)
                finally:
                    save_cache(directory / "transitions.npz", graph)
                peak = torch.cuda.max_memory_allocated(device) / 2**20
                summary["results"].append(dict(text_id=text_id, source=source, peak_allocated_mib=peak,
                                               process_peak_rss_after_save_mib=mib(memory.read()["peak"]),
                                               generation_seconds=target_seconds, **finite_json(final)))
                write_json(summary_path, summary)
                print(f"  {final['stop_reason']}: {final['unique_states']:,} states | "
                      f"{final['wall_seconds']:.1f}s | width {final['width_nats']:.6g} nats", flush=True)
        summary["status"] = "complete"
    except (Exception, KeyboardInterrupt, SystemExit) as exc:
        summary.update(status="stopped" if isinstance(exc, KeyboardInterrupt) else "failed",
                       error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        summary["reached_epsilon_within_limits"] = sum(r["stop_reason"] == "epsilon" for r in summary["results"])
        estimates = [r["ram"]["estimated_total_states"] for r in summary["results"]
                     if r["ram"]["estimated_total_states"] is not None]
        summary["ram_capacity"] = dict(texts_with_estimate=len(estimates),
                                       min_estimated_total_states=min(estimates, default=None))
        summary["wall_seconds"] = time.perf_counter() - started
        write_json(summary_path, summary)
