"""Sparse first-exit likelihood bounds for the one-position reveal sampler."""

import heapq
import math
import time


NEG_INF = -math.inf
# Work with logK shifted down by this margin per step. See PILOT.md.
LOG_MARGIN = 1e-10


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def logadd(a, b):
    if b > a:
        a, b = b, a
    return a if b == NEG_INF else a + math.log1p(math.exp(b - a))


class TailBounds:
    """Bounds from the last two positions, computed from rows in the cache."""

    def __init__(self, root, rows):
        self.last = {bit: rows[bit][0] - LOG_MARGIN if bit in rows else 0.0
                     for bit in bits(root)}
        self.order = sorted(self.last, key=self.last.get, reverse=True)
        self.pairs = {}
        self.neighbors = {}
        for state, row in rows.items():
            if len(row) == 2:
                i, j = bits(state)
                summed = logadd(row[0] - LOG_MARGIN + self.last[j], row[1] - LOG_MARGIN + self.last[i])
                self.pairs[state] = min(summed, max(self.last[i], self.last[j]))
                self.neighbors[i] = self.neighbors.get(i, 0) | j
                self.neighbors[j] = self.neighbors.get(j, 0) | i

    def bound(self, mask):
        if mask in self.last:
            return self.last[mask]
        best = NEG_INF
        # Visit pairs in descending order of the larger one-mask bound.
        # A missing pair reaches that bound, so it can end the scan early.
        for first in self.order:
            if not (mask & first):
                continue
            mask ^= first
            cap = self.last[first]
            if not mask or cap <= best:
                break
            if mask & ~self.neighbors.get(first, 0):
                return cap
            for second in bits(mask):
                best = max(best, self.pairs[first | second])
        return best


class PartialGraph:
    """Cache queried rows and distribute new mass until its first unknown row."""

    def __init__(self, n):
        self.n = n
        self.root = (1 << n) - 1
        self.rows = {}  # Remaining-position mask -> raw logK in increasing position order.
        self.frontier = {self.root: 0.0}
        self.lower = NEG_INF

    def add_rows(self, masks, rows):
        if len(masks) != len(rows) or len(set(masks)) != len(masks):
            raise ValueError("Expected one transition row per unique mask")
        for mask, row in zip(masks, rows):
            if not 0 < mask <= self.root or mask in self.rows or len(row) != mask.bit_count():
                raise ValueError(f"Invalid or previously queried mask {mask:#x}")
            if any(not x <= 0.0 for x in row) or math.fsum(map(math.exp, row)) > math.exp(LOG_MARGIN):
                raise ValueError(f"Invalid transition probabilities for mask {mask:#x}")
        self.rows.update((mask, tuple(row)) for mask, row in zip(masks, rows))
        # Accumulate all newly released mass before visiting a descendant.
        # Removing a bit always decreases the mask, so descending IDs give a topological order.
        pending = {mask: self.frontier.pop(mask) for mask in masks if mask in self.frontier}
        queue = [-mask for mask in pending]
        heapq.heapify(queue)
        while queue:
            state = -heapq.heappop(queue)
            mass = pending.pop(state)
            for bit, logp in zip(bits(state), self.rows[state]):
                if logp == NEG_INF:
                    continue
                child = state ^ bit
                contribution = mass + (logp - LOG_MARGIN)
                if not child:
                    self.lower = logadd(self.lower, contribution)
                elif child in self.rows:
                    if child not in pending:
                        heapq.heappush(queue, -child)
                    pending[child] = logadd(pending.get(child, NEG_INF), contribution)
                else:
                    self.frontier[child] = logadd(self.frontier.get(child, NEG_INF), contribution)

    def assess(self, count):
        """Return log lower, log upper and the largest first-exit contributions."""
        tail = TailBounds(self.root, self.rows)
        residual = NEG_INF
        leaders = []
        for state, mass in self.frontier.items():
            score = mass + tail.bound(state)
            if score == NEG_INF:
                continue
            residual = logadd(residual, score)
            item = (score, -state)
            if len(leaders) < count:
                heapq.heappush(leaders, item)
            elif item > leaders[0]:
                heapq.heapreplace(leaders, item)
        upper = min(0.0, logadd(self.lower, residual) + 2 * self.n * LOG_MARGIN)
        lower = min(0.0, self.lower)
        return lower, upper, [-state for _, state in sorted(leaders, reverse=True)]


def run_trial(graph, query, *, epsilon, max_states, seconds, batch_size, checkpoint_rows,
              on_checkpoint=None, clock=time.perf_counter):
    """Buy a witness, last-one rows, then the largest remaining upper-bound terms."""
    started = clock()
    oracle_seconds = 0.0
    oracle_batches = 0

    def buy(states):
        nonlocal oracle_seconds, oracle_batches
        states = [s for s in states if s not in graph.rows]
        states = states[:max_states - len(graph.rows)]
        for start in range(0, len(states), batch_size):
            before = clock()
            if before - started >= seconds:
                break
            batch = states[start:start + batch_size]
            rows = list(query(batch))
            oracle_seconds += clock() - before
            oracle_batches += 1
            graph.add_rows(batch, rows)

    def checkpoint(phase):
        lower, upper, leaders = graph.assess(checkpoint_rows)
        elapsed = clock() - started
        width = upper - lower if math.isfinite(lower) else math.inf
        within_epsilon = width <= epsilon
        reason = None
        if elapsed > seconds:
            reason = "time_limit"
        elif within_epsilon:
            reason = "epsilon"
        elif upper == NEG_INF:
            reason = "zero_mass"
        elif len(graph.rows) >= max_states:
            reason = "state_limit"
        elif elapsed >= seconds:
            reason = "time_limit"
        elif not leaders:
            reason = "frontier_exhausted"
        snapshot = dict(phase=phase, unique_states=len(graph.rows), frontier_states=len(graph.frontier),
                        oracle_batches=oracle_batches, oracle_seconds=oracle_seconds,
                        wall_seconds=elapsed, log_lower=lower, log_upper=upper, width_nats=width,
                        within_epsilon=within_epsilon, stop_reason=reason)
        if on_checkpoint:
            on_checkpoint(snapshot)
        return snapshot, leaders

    state = graph.root
    while state:
        buy([state])
        row = graph.rows.get(state)
        if row is None:
            break
        logp, bit = max(zip(row, bits(state)))
        if logp == NEG_INF:
            break
        state ^= bit
    snapshot, leaders = checkpoint("witness")
    if snapshot["stop_reason"]:
        return snapshot

    last = [s for s in bits(graph.root) if s not in graph.rows]
    for start in range(0, len(last), checkpoint_rows):
        buy(last[start:start + checkpoint_rows])
        snapshot, leaders = checkpoint("last1")
        if snapshot["stop_reason"]:
            return snapshot

    while not snapshot["stop_reason"]:
        buy(leaders)
        snapshot, leaders = checkpoint("frontier")
    return snapshot
