"""Round-robin, resumable interval search with no time or query budget."""

from collections import deque
from hashlib import sha256
import json
import os
from random import Random
import time

import numpy as np
import torch

from collect import MASK_ID, prepare_model, sample_continuations, write_json
from intervals import PartialGraph, bits, trial_checkpoints
from pilot import finite_json, make_query, run_metadata, save_cache
from progress import render
from ram import LinuxRam, mib


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_texts(args, windows, device, model):
    for index, (prompt, corpus) in enumerate(windows):
        seed = args.seed * 1_000_003 + index
        for source in ("corpus", "generated"):
            directory = args.out / f"{index:03d}-{source}"
            directory.mkdir(exist_ok=args.resume)
            path = directory / "text.json"
            if path.exists():
                text = read_json(path)
                if (text["prompt_ids"] != prompt or text["source"] != source
                        or text["prompt_id"] != index or len(text["response_ids"]) != args.n
                        or (source == "corpus" and text["response_ids"] != corpus)):
                    raise ValueError(f"Different text for {directory.name}")
            else:
                target, order, elapsed = corpus, None, 0.0
                if source == "generated":
                    generator = torch.Generator(device=device).manual_seed(seed)
                    start = time.perf_counter()
                    answers, orders = sample_continuations(model, [prompt], args.n, 1,
                                                           args.temperature, generator, device)
                    target, order = answers[0], orders[0]
                    elapsed = time.perf_counter() - start
                text = dict(prompt_id=index, source=source, prompt_ids=prompt, response_ids=target,
                            sampler_order=order, generator_seed=seed if source == "generated" else None,
                            generation_seconds=elapsed)
                write_json(path, text)
            if MASK_ID in text["response_ids"]:
                raise ValueError(f"Reserved mask in {directory.name}")
            yield directory, text, 2 * seed + (source == "generated")


def restore(directory, graph, rng, fingerprint, saved_states):
    """Replay committed rounds in order, preserving frontier order and RNG state."""
    history = []
    for index, path in enumerate(sorted((directory / "rounds").glob("*.npz"))):
        if path.stem != f"{index:012d}":
            raise ValueError(f"Missing checkpoint before {path}")
        with np.load(path, allow_pickle=False) as data:
            if data["text_sha256"].item() != fingerprint:
                raise ValueError(f"Checkpoint belongs to another text: {path}")
            masks = [int.from_bytes(row.tobytes(), "little") for row in data["remaining_mask_le"]]
            values = data["logk"]
            if values.shape != (len(masks), graph.n):
                raise ValueError(f"Invalid transition shape in {path}")
            rows = [[row[bit.bit_length() - 1] for bit in bits(mask)]
                    for mask, row in zip(masks, values.tolist())]
            graph.add_rows(masks, rows)
            if rng is not None:
                version, state, gaussian = json.loads(data["random_state"].item())
                rng.setstate((version, tuple(state), gaussian))
            snapshot = json.loads(data["snapshot"].item())
            if snapshot["unique_states"] != len(graph.rows):
                raise ValueError(f"Incorrect number of states in {path}")
            history.append(snapshot)
    if len(graph.rows) < saved_states:
        raise ValueError(f"Missing checkpoint data for {directory.name}")
    # A kill between committing the NPZ and appending the trace is recoverable.
    tmp = directory / "trace.tmp"
    with tmp.open("w", encoding="utf-8") as trace:
        for row in history:
            trace.write(json.dumps(row) + "\n")
    os.replace(tmp, directory / "trace.jsonl")
    return history


def search_text(args, directory, text, seed, device, model, memory, history, saved_states):
    graph = PartialGraph(args.n)
    rng = Random(seed) if args.interval_search == "stratified_residual" else None
    fingerprint = sha256((directory / "text.json").read_bytes()).hexdigest()
    rounds = directory / "rounds"
    rounds.mkdir(exist_ok=args.resume)
    if args.resume:
        history.extend(restore(directory, graph, rng, fingerprint, saved_states))
    last = history[-1] if history else {}
    if last.get("stop_reason"):
        if not (directory / "transitions.npz").exists():
            save_cache(directory / "transitions.npz", graph)
        yield last
        return

    oracle = make_query(model, text["prompt_ids"], text["response_ids"], args.temperature, device)
    new_masks = []

    def query(masks):
        rows = oracle(masks)
        new_masks.extend(masks)
        return rows

    search = trial_checkpoints(graph, query, epsilon=args.epsilon, max_states=None, seconds=None,
                               batch_size=args.batch_size, checkpoint_rows=args.checkpoint_rows,
                               stratified_rng=rng)
    elapsed = last.get("wall_seconds", 0.0)
    start = time.perf_counter()
    for snapshot in search:
        # The first assessment on restart reconstructs the queue without a model call.
        if not new_masks and last:
            for key in ("log_lower", "log_upper"):
                if finite_json(snapshot)[key] != last[key]:
                    raise ValueError(f"Restored {key} differs for {directory.name}")
            start = time.perf_counter()
            continue
        elapsed += time.perf_counter() - start
        snapshot["wall_seconds"] = elapsed
        for key in ("oracle_batches", "oracle_seconds"):
            snapshot[key] += last.get(key, 0)
        ram = memory.read()
        snapshot["ram"] = dict(rss_mib=mib(ram["rss"]), host_available_mib=mib(ram["host_available"]),
                               cgroup_available_mib=mib(ram["cgroup_available"]))
        row = finite_json(snapshot)
        line = json.dumps(row, allow_nan=False)
        save_cache(rounds / f"{len(history):012d}.npz", graph, states=new_masks,
                   snapshot=line, text_sha256=fingerprint,
                   random_state=json.dumps(rng.getstate() if rng else None))
        new_masks.clear()
        with (directory / "trace.jsonl").open("a", encoding="utf-8") as trace:
            trace.write(line + "\n")
        history.append(row)
        if row["stop_reason"]:
            save_cache(directory / "transitions.npz", graph)
        yield row
        start = time.perf_counter()


def run(args):
    summary_path = args.out / "summary.json"
    summary = run_metadata(args, "interval_until_converged", ("convergence.py", "progress.py"))
    previous_seconds = 0.0
    if args.resume:
        previous = read_json(summary_path)
        ignored = {"resume", "out"}
        settings = {k: v for k, v in summary["settings"].items() if k not in ignored}
        if any(previous["settings"].get(k) != v for k, v in settings.items()):
            raise ValueError("Resume requires the original search settings and --out")
        for key in ("kind", "model_revision", "corpus_revision", "mask_token_id", "log_margin", "code_sha256"):
            if previous[key] != summary[key]:
                raise ValueError(f"Resume mismatch: {key}")
        if previous["status"] == "complete":
            print("All texts already within epsilon.", flush=True)
            return
        summary["results"] = previous["results"]
        previous_seconds = previous.get("wall_seconds", 0.0)
        summary["wall_seconds"] = previous_seconds
    started = time.perf_counter()
    histories = {}
    pending = deque()
    write_json(summary_path, summary)
    try:
        windows, device, model = prepare_model(args)
        summary.update(device=torch.cuda.get_device_name(device),
                       device_memory_bytes=torch.cuda.get_device_properties(device).total_memory)
        memory = LinuxRam()
        results = {r["text_id"]: r for r in summary["results"]}
        for directory, text, seed in prepare_texts(args, windows, device, model):
            name = directory.name
            histories[name] = []
            saved_states = results.get(name, {}).get("unique_states", 0)
            search = search_text(args, directory, text, seed, device, model, memory, histories[name], saved_states)
            pending.append((name, search))
        summary["setup_seconds"] = time.perf_counter() - started
        last_render = -float("inf")
        while pending:
            name, search = pending.popleft()
            row = next(search)
            if row["stop_reason"]:
                search.close()
            else:
                pending.append((name, search))
            results[name] = dict(text_id=name, source=name.split("-")[1], **row)
            summary["results"] = list(results.values())
            summary["reached_epsilon_within_limits"] = sum(r["within_epsilon"] for r in results.values())
            summary["wall_seconds"] = previous_seconds + time.perf_counter() - started
            write_json(summary_path, summary)
            print(f"{name} | {row['unique_states']:,} states | {row['wall_seconds']:.1f}s | "
                  f"logL={row['log_lower']} logU={row['log_upper']} gap={row['width_nats']} | "
                  f"{row['stop_reason'] or row['phase']}", flush=True)
            if pending and (len(histories[name]) == 1 or row["stop_reason"]
                            or time.perf_counter() - last_render >= 30):
                render(args.out, summary, histories)
                last_render = time.perf_counter()
        converged = summary["reached_epsilon_within_limits"] == summary["planned_texts"]
        summary["status"] = "complete" if converged else "incomplete"
    except (Exception, KeyboardInterrupt, SystemExit) as exc:
        summary.update(status="stopped" if isinstance(exc, KeyboardInterrupt) else "failed",
                       error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        summary["wall_seconds"] = previous_seconds + time.perf_counter() - started
        write_json(summary_path, summary)
        if any(histories.values()):
            render(args.out, summary, histories)
