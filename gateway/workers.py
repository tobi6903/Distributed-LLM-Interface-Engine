"""What the gateway knows about each worker, and how it chooses one."""
import asyncio
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from itertools import count



@dataclass(frozen=True)
class RequestInfo:
    """What a router can know before a request runs."""
    prompt_tokens: int
    max_tokens: int            # the cap the client asked for, not the real length
    predicted_output: float
    prefix: int | None = None  # which shared opening the prompt starts with, if any


@dataclass(eq=False)
class Flight:
    """One request currently sent to a worker."""
    tokens_left: int  # estimated prompt tokens plus output still to come


@dataclass(eq=False)
class Worker:
    url: str
    alive: bool = True
    failures: int = 0
    stats: dict = field(default_factory=dict)     # last /health reply
    flights: set = field(default_factory=set)
    seconds_per_token: float = 0.04               # recent, smoothed
    down: asyncio.Event = field(default_factory=asyncio.Event)  # set while dead

    def mark_down(self) -> None:
        self.alive = False
        self.stats = {}  # its last report no longer means anything
        self.down.set()

    def mark_up(self) -> None:
        self.failures = 0
        if not self.alive:
            self.alive = True
            self.stats = {}
            self.down = asyncio.Event()

    def observe(self, gap_s: float) -> None:
        self.seconds_per_token = 0.9 * self.seconds_per_token + 0.1 * gap_s

    def memory_used(self) -> float:
        total = self.stats.get("cache_blocks")
        return self.stats.get("cache_blocks_used", 0) / total if total else 0.0


class RoundRobin:
    def __init__(self):
        self._turn = count()

    def choose(self, workers: list[Worker], request: "RequestInfo | None" = None) -> Worker:
        return workers[next(self._turn) % len(workers)]


class LeastConnections(RoundRobin):
    """Fewest requests in flight from this gateway."""

    def key(self, worker: Worker):
        return len(worker.flights)

    def choose(self, workers: list[Worker], request: "RequestInfo | None" = None) -> Worker:
        best = min(map(self.key, workers))
        return super().choose([w for w in workers if self.key(w) == best])  # take turns on ties


class LeastQueue(LeastConnections):
    """Shortest queue as the worker last reported it; it can be a moment out of date."""

    def key(self, worker: Worker):
        return (worker.stats.get("queued", 0), len(worker.flights))


class LoadAware(LeastConnections):
    """Least estimated time to clear outstanding work, penalising a nearly full cache."""

    def key(self, worker: Worker):
        work = sum(f.tokens_left for f in worker.flights) * worker.seconds_per_token
        used = worker.memory_used()
        return (used > 0.9, work)


class CacheAware(LeastConnections):
    """Send a request to a worker that holds its opening, unless that worker has
    more than `slack` requests beyond the least busy one.

    The router remembers what it sent where; it does not ask the workers.
    """

    def __init__(self, slack: int = 2, remember: int = 8):
        super().__init__()
        self.slack, self.remember = slack, remember
        self.held: dict[str, OrderedDict] = {}

    def choose(self, workers: list[Worker], request: "RequestInfo | None" = None) -> Worker:
        prefix = request.prefix if request else None
        if prefix is None:
            return super().choose(workers)
        least = min(len(w.flights) for w in workers)
        holders = [w for w in workers if prefix in self.held.get(w.url, ())
                   and len(w.flights) - least <= self.slack]
        chosen = super().choose(holders or workers)
        held = self.held.setdefault(chosen.url, OrderedDict())
        held[prefix] = True
        held.move_to_end(prefix)
        while len(held) > self.remember:
            held.popitem(last=False)
        return chosen


class AdaptiveCacheAware(CacheAware):
    """Cache-aware routing whose load limit depends on how popular the opening is.

    An opening that makes up a large part of recent traffic can swamp one worker,
    so it gets a tight limit and spreads to others early. A rare one cannot, so
    it may wait longer for its cached worker:

        limit = base / (share of recent requests x number of workers), in [base, cap]
    """

    def __init__(self, base: int = 2, cap: int = 8, window: int = 100, remember: int = 8):
        super().__init__(base, remember)
        self.base, self.cap = base, cap
        self.recent: deque = deque(maxlen=window)

    def limit(self, prefix, workers: int) -> float:
        share = self.recent.count(prefix) / len(self.recent)
        return min(self.cap, max(self.base, self.base / (share * workers)))

    def choose(self, workers: list[Worker], request: "RequestInfo | None" = None) -> Worker:
        if request and request.prefix is not None:
            self.recent.append(request.prefix)
            self.slack = self.limit(request.prefix, len(workers))
        return super().choose(workers, request)


POLICIES = {"round-robin": RoundRobin, "least-connections": LeastConnections,
            "least-queue": LeastQueue, "load-aware": LoadAware, "cache-aware": CacheAware,
            "cache-aware-adaptive": AdaptiveCacheAware}
