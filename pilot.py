"""Time a budgeted interval estimate on a small, fixed iLLaDA sample."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import time

from intervals import LOG_MARGIN, PartialGraph, bits, run_trial


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory for this pilot")
    parser.add_argument("--n", type=int, default=128)
    parser.add_argument("--prompts", type=int, default=2, help="one corpus and one generated text per prompt")
    parser.add_argument("--prefix-len", type=int, default=64)
    parser.add_argument("--split", choices=["train", "heldout"], default="heldout")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--batch-size", type=int, default=2, help="maximum model rows per GPU batch")
    parser.add_argument("--checkpoint-rows", type=int, default=64,
                        help="maximum new states per checkpoint after the witness")
    parser.add_argument("--epsilon", type=float, default=0.1, help="target width in nats per text")
    parser.add_argument("--max-states", type=int, default=4096, help="maximum unique queries per text")
    parser.add_argument("--seconds-per-text", type=float, default=300.0)
    args = parser.parse_args()
    if not 1 <= args.n <= 128:
        parser.error("--n must be between 1 and 128")
    if min(args.prompts, args.prefix_len, args.batch_size, args.checkpoint_rows, args.max_states) < 1:
        parser.error("prompts, prefix length, batch size, checkpoint rows and max states must be positive")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    for name in ("epsilon", "temperature", "seconds_per_text"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"{name.replace('_', '-')} must be finite and positive")
    return args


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
                                temperature, False, False, keep_fp64=True)
            for index, logk in zip(indices, stats["logq"] + stats["logsel"]):
                rows[index] = logk.tolist()
        return rows

    return query


def save_cache(path, graph):
    import numpy as np

    byte_width = (graph.n + 7) // 8
    masks = np.empty((len(graph.rows), byte_width), np.uint8)
    values = np.full((len(graph.rows), graph.n), -np.inf, np.float64)
    for index, (mask, row) in enumerate(graph.rows.items()):
        masks[index] = list(mask.to_bytes(byte_width, "little"))
        positions = [bit.bit_length() - 1 for bit in bits(mask)]
        values[index, positions] = row
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, remaining_mask_le=masks, logk=values)
    os.replace(tmp, path)


def finite_json(snapshot):
    # Keep JSON standard. The column determines the sign of a missing infinity.
    return {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in snapshot.items()}


def run(args):
    import numpy as np
    import torch
    from collect import (CORPUS, CORPUS_REVISION, MASK_ID, MODEL, MODEL_REVISION,
                         prepare_model, sample_continuations, write_json)

    started = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=False)
    summary_path = args.out / "summary.json"
    code = Path(__file__).resolve().parent
    summary = dict(
        kind="interval_timing_pilot", status="running",
        settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        model=MODEL, model_revision=MODEL_REVISION, corpus=CORPUS, corpus_revision=CORPUS_REVISION,
        mask_token_id=MASK_ID, log_margin=LOG_MARGIN, python=platform.python_version(),
        numpy=np.__version__, torch=torch.__version__, cuda=torch.version.cuda,
        code_sha256={name: sha256((code / name).read_bytes()).hexdigest()
                     for name in ("collect.py", "intervals.py", "pilot.py")},
        planned_texts=2 * args.prompts, results=[],
    )
    write_json(summary_path, summary)
    try:
        windows, device, response_logits = prepare_model(args)
        summary.update(device=torch.cuda.get_device_name(device),
                       device_memory_bytes=torch.cuda.get_device_properties(device).total_memory,
                       setup_seconds=time.perf_counter() - started)
        write_json(summary_path, summary)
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
                try:
                    with (directory / "trace.jsonl").open("w", encoding="utf-8") as trace:
                        def record(snapshot):
                            trace.write(json.dumps(finite_json(snapshot), allow_nan=False) + "\n")
                            trace.flush()

                        final = run_trial(graph, query, epsilon=args.epsilon, max_states=args.max_states,
                                          seconds=args.seconds_per_text, batch_size=args.batch_size,
                                          checkpoint_rows=args.checkpoint_rows, on_checkpoint=record)
                finally:
                    save_cache(directory / "transitions.npz", graph)
                peak = torch.cuda.max_memory_allocated(device) / 2**20
                summary["results"].append(dict(text_id=text_id, source=source, peak_allocated_mib=peak,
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
        summary["wall_seconds"] = time.perf_counter() - started
        write_json(summary_path, summary)


if __name__ == "__main__":
    run(parse_args())
