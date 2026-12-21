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
        if not mask:
            return 0.0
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
        self._pending = {}

    def add_rows(self, masks, rows, *, defer=False):
        """Store validated rows. A rollout can defer propagation until assessment."""
        if len(masks) != len(rows) or len(set(masks)) != len(masks):
            raise ValueError("Expected one transition row per unique mask")
        for mask, row in zip(masks, rows):
            if not 0 < mask <= self.root or mask in self.rows or len(row) != mask.bit_count():
                raise ValueError(f"Invalid or previously queried mask {mask:#x}")
            if any(not x <= 0.0 for x in row) or math.fsum(map(math.exp, row)) > math.exp(LOG_MARGIN):
                raise ValueError(f"Invalid transition probabilities for mask {mask:#x}")
        self.rows.update((mask, tuple(row)) for mask, row in zip(masks, rows))
        for mask in masks:
            if mask in self.frontier:
                self._pending[mask] = self.frontier.pop(mask)
        if not defer:
            self._propagate()

    def _propagate(self):
        # Accumulate all newly released mass before visiting a descendant.
        # Removing a bit always decreases the mask, so descending IDs give a topological order.
        pending = self._pending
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
        lower, upper, _, leaders = self._assess(count, TailBounds(self.root, self.rows))
        return lower, upper, leaders

    def first_exit_scores(self, tail):
        if self._pending:
            self._propagate()
        for state, mass in self.frontier.items():
            score = mass + tail.bound(state)
            if score != NEG_INF:
                yield state, score

    def _assess(self, count, tail):
        residual = NEG_INF
        leaders = []
        for state, score in self.first_exit_scores(tail):
            residual = logadd(residual, score)
            if not count:
                continue
            item = (score, -state)
            if len(leaders) < count:
                heapq.heappush(leaders, item)
            elif item > leaders[0]:
                heapq.heapreplace(leaders, item)
        upper = min(0.0, logadd(self.lower, residual) + 2 * self.n * LOG_MARGIN)
        lower = min(0.0, self.lower)
        return lower, upper, residual, [-state for _, state in sorted(leaders, reverse=True)]


def stratified_exits(scores, total, count, rng):
    """Draw one first exit per equal-mass stratum without storing the frontier twice."""
    thresholds = []
    for index in range(count):
        fraction = (index + rng.random()) / count
        thresholds.append(total + math.log(fraction) if fraction else NEG_INF)
    cumulative = NEG_INF
    selected = []
    for state, score in scores:
        cumulative = logadd(cumulative, score)
        # A draw on the boundary belongs to the next half-open bin.
        # The last log threshold can round up to the total.
        while cumulative > thresholds[len(selected)] or cumulative == total:
            selected.append(state)
            if len(selected) == count:
                return selected
    raise ValueError("Stratified sampling needs the total mass of the supplied scores")


def complete_exits(states, graph, tail, buy, limit, rng):
    """Query sampled paths in parallel and use only their exact rows for the bounds."""
    while states:
        unknown = [state for state in dict.fromkeys(states) if state not in graph.rows]
        if len(unknown) > limit - len(graph.rows):
            break
        buy(unknown)
        following = []
        for state in states:
            row = graph.rows.get(state)
            if row is None:
                return
            children = [state ^ bit for bit in bits(state)]
            guide = [logp + tail.bound(child) for child, logp in zip(children, row)]
            best = max(guide)
            if best != NEG_INF:
                child = rng.choices(children, weights=[math.exp(value - best) for value in guide])[0]
                if child:
                    following.append(child)
        states = following


def trial_checkpoints(graph, query, *, epsilon, max_states, seconds, batch_size, checkpoint_rows,
                      clock=time.perf_counter, stratified_rng=None):
    """Yield after each round, so several texts can share one model."""
    if seconds is None:
        seconds = math.inf
    started = clock()
    oracle_seconds = 0.0
    oracle_batches = 0

    def buy(states):
        nonlocal oracle_seconds, oracle_batches
        states = [s for s in states if s not in graph.rows]
        if max_states is not None:
            states = states[:max_states - len(graph.rows)]
        for start in range(0, len(states), batch_size):
            before = clock()
            if before - started >= seconds:
                break
            batch = states[start:start + batch_size]
            rows = list(query(batch))
            oracle_seconds += clock() - before
            oracle_batches += 1
            # Both policies fix their frontier at the start of a round. A path
            # needs new rows immediately, but shared descendants only need one
            # mass update at the next checkpoint.
            graph.add_rows(batch, rows, defer=True)

    def checkpoint(phase):
        tail = TailBounds(graph.root, graph.rows)
        count = checkpoint_rows if stratified_rng is None else 0
        lower, upper, residual, leaders = graph._assess(count, tail)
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
        elif max_states is not None and len(graph.rows) >= max_states:
            reason = "state_limit"
        elif elapsed >= seconds:
            reason = "time_limit"
        elif residual == NEG_INF:
            reason = "frontier_exhausted"
        snapshot = dict(phase=phase, unique_states=len(graph.rows), frontier_states=len(graph.frontier),
                        oracle_batches=oracle_batches, oracle_seconds=oracle_seconds,
                        wall_seconds=elapsed, log_lower=lower, log_upper=upper, width_nats=width,
                        within_epsilon=within_epsilon, stop_reason=reason)
        return snapshot, leaders, residual, tail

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
    snapshot, leaders, residual, tail = checkpoint("witness")
    yield snapshot
    if snapshot["stop_reason"]:
        return

    last = [s for s in bits(graph.root) if s not in graph.rows]
    for start in range(0, len(last), checkpoint_rows):
        buy(last[start:start + checkpoint_rows])
        snapshot, leaders, residual, tail = checkpoint("last1")
        yield snapshot
        if snapshot["stop_reason"]:
            return

    while not snapshot["stop_reason"]:
        if stratified_rng is None:
            buy(leaders)
            phase = "frontier"
        else:
            capacity = checkpoint_rows
            if max_states is not None:
                capacity = min(capacity, max_states - len(graph.rows))
            count = max(1, capacity // graph.n)
            exits = stratified_exits(graph.first_exit_scores(tail), residual, count, stratified_rng)
            complete_exits(exits, graph, tail, buy, len(graph.rows) + capacity, stratified_rng)
            phase = "stratified_residual"
        snapshot, leaders, residual, tail = checkpoint(phase)
        yield snapshot


def run_trial(graph, query, *, on_checkpoint=None, **options):
    """Run a single text to its stopping condition and return its final snapshot."""
    for snapshot in trial_checkpoints(graph, query, **options):
        if on_checkpoint:
            on_checkpoint(snapshot)
    return snapshot
