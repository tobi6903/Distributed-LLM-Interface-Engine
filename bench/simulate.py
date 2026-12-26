"""Simulate several workers to compare routing policies without a GPU.

Each simulated worker runs the real scheduler (engine/scheduler.py); only the
model is replaced by a cost model fitted to measured timings. Each worker is
assumed to have its own GPU.

Usage: python -m bench.simulate             compare policies
       python -m bench.simulate --validate  compare one worker with real runs
       python -m bench.simulate --scenarios where might routing matter?
"""
import argparse
import json
import statistics
from collections import OrderedDict
from pathlib import Path

import torch

from engine.blocks import BlockPool
from engine.scheduler import Batcher, Sequence
from gateway.predictor import LengthPredictor
from gateway.workers import POLICIES, Flight, LeastConnections, RequestInfo, Worker

from .loadgen import make_specs, percentile

CAP = 256  # every request asks for this many tokens at most, so the cap reveals nothing
OUT = Path("results/m5")


def fit(rows: list[list[float]], seconds: list[float]) -> list[float]:
    a = torch.tensor(rows, dtype=torch.float64)
    b = torch.tensor(seconds, dtype=torch.float64)[:, None]
    return torch.linalg.lstsq(a, b).solution[:, 0].tolist()


class CostModel:
    """decode step = a + b*batch + c*batch*longest;  prefill = d + e*tokens;  prompt tokens = f + g*words"""

    def __init__(self):
        steps = json.loads(Path("results/profile/steps.json").read_text())
        self.decode_fit = fit([[1, r["batch"], r["batch"] * r["context"]] for r in steps],
                              [r["decode_ms"] / 1000 for r in steps])
        calls = [c for path in sorted(Path("results/profile").glob("*_seed*.json"))
                 for c in json.loads(path.read_text())["second pass"]["calls"] if c["kind"] == "prefill"]
        self.prefill_fit = fit([[1, c["tokens_in"]] for c in calls], [c["seconds"] for c in calls])
        pairs = []
        for seed in range(5):
            real = json.loads(Path(f"results/m3/continuous_rate1.0_seed{seed}.json").read_text())["requests"]
            specs = make_specs(30, 1.0, "mixed", seed)
            pairs += [([1, s.prompt_words], r["prompt_tokens"]) for s, r in zip(specs, real)]
        self.words_fit = fit([p[0] for p in pairs], [p[1] for p in pairs])

    def decode(self, batch: int, longest: int) -> float:
        a, b, c = self.decode_fit
        return max(a + b * batch + c * batch * longest, 0.01)

    def prefill(self, tokens: int) -> float:
        d, e = self.prefill_fit
        return max(d + e * tokens, 0.01)

    def prompt_tokens(self, words: int) -> int:
        f, g = self.words_fit
        return round(f + g * words)


class SimRunner:
    """Stands in for the model: adds up time instead of computing."""

    def __init__(self, cost: CostModel, slowdown: float = 1.0):
        self.cost, self.slowdown, self.elapsed = cost, slowdown, 0.0
        self.prefixes: OrderedDict = OrderedDict()  # shared openings held, oldest first
        self.prefix_slots = 0

    def prefill(self, s):
        tokens = len(s.tokens)
        prefix, prefix_tokens = getattr(s, "prefix", (None, 0))
        if prefix is not None and self.prefix_slots:
            if prefix in self.prefixes:
                tokens -= prefix_tokens  # already computed
                s.prefix_hit = True
            self.prefixes[prefix] = True
            self.prefixes.move_to_end(prefix)
            while len(self.prefixes) > self.prefix_slots:
                self.prefixes.popitem(last=False)
        self.elapsed += self.slowdown * self.cost.prefill(tokens)
        s.length = len(s.tokens)
        return torch.zeros(2)

    def decode(self, sequences):
        self.elapsed += self.slowdown * self.cost.decode(len(sequences), max(s.length for s in sequences))
        for s in sequences:
            s.length += 1
        return [torch.zeros(2)] * len(sequences)


class Oracle(LeastConnections):
    """Knows the true length of every reply. Impossible in practice: it shows
    roughly how much a better length estimate could be worth."""

    def key(self, worker: Worker):
        return (sum(f.tokens_left for f in worker.flights), len(worker.flights))


class SimWorker:
    def __init__(self, name, cost, max_batch, cache_tokens, slowdown):
        self.info = Worker(name)
        pool = BlockPool(cache_tokens // 16, 16)
        self.runner = SimRunner(cost, slowdown)
        self.batcher = Batcher(self.runner, pool, "continuous", max_batch)
        self.busy_until, self.outputs = None, []

    def report(self):
        pool = self.batcher.pool
        self.info.stats = {"queued": len(self.batcher.waiting), "running": len(self.batcher.running),
                           "cache_blocks": pool.num_blocks, "cache_blocks_used": pool.num_blocks - pool.free_blocks}

    def start_step(self, now):
        if self.busy_until is None and self.batcher.delay(now) is not None:
            before = self.runner.elapsed
            self.outputs = self.batcher.step(now)
            self.busy_until = now + (self.runner.elapsed - before)


def simulate(policy: str, specs, cost: CostModel, workers: int = 3, max_batch: int = 8,
             cache_tokens: int = 16384, report_every: float = 0.5,
             slowdowns: tuple = (), prefixes: list | None = None, prefix_slots: int = 0) -> list[dict]:
    """`policy` is a policy name or a router object. `prefixes` gives each request
    a (shared opening id, its length in tokens); `prefix_slots` is how many
    openings a worker can keep, taken out of its KV cache."""
    if not isinstance(policy, str):
        router = policy
    else:
        router = Oracle() if policy == "oracle" else POLICIES[policy]()
    predictor = LengthPredictor()
    pool = [SimWorker(f"w{i}", cost, max_batch, cache_tokens,
                      slowdowns[i] if i < len(slowdowns) else 1.0) for i in range(workers)]
    if prefix_slots and prefixes:
        reserved = prefix_slots * max(tokens for _, tokens in prefixes)
        pool = [SimWorker(w.info.url, cost, max_batch, cache_tokens - reserved, w.runner.slowdown) for w in pool]
        for w in pool:
            w.runner.prefix_slots = prefix_slots
    pending = list(enumerate(specs))
    records, next_report, now = [None] * len(specs), 0.0, 0.0
    while pending or any(w.busy_until is not None for w in pool):
        arrival = pending[0][1].at if pending else float("inf")
        now = min([arrival] + [w.busy_until for w in pool if w.busy_until is not None])
        while now >= next_report:  # routers see worker reports only now and then
            for w in pool:
                w.report()
            next_report += report_every
        for w in pool:
            if w.busy_until is not None and w.busy_until <= now:
                for out in w.outputs:
                    i, flight, last = out.sequence.owner
                    record = records[i]
                    record.setdefault("first", now)
                    flight.tokens_left -= 1
                    if last[0] is not None:
                        w.info.observe(now - last[0])
                    last[0] = now
                    if out.finished:
                        record["end"] = now
                        record["prefix_hit"] = record.pop("sequence").prefix_hit
                        w.info.flights.discard(flight)
                        predictor.observe(record["prompt_tokens"], len(out.sequence.generated))
                w.outputs, w.busy_until = [], None
        while pending and pending[0][1].at <= now:
            i, spec = pending.pop(0)
            prompt, length = cost.prompt_tokens(spec.prompt_words), spec.max_tokens
            prefix = prefixes[i] if prefixes else (None, 0)
            prompt += prefix[1]
            guess = predictor.predict(prompt, CAP)
            chosen = router.choose([w.info for w in pool], RequestInfo(prompt, CAP, guess, prefix[0]))
            worker = next(w for w in pool if w.info is chosen)
            # Only the oracle may see the real length; others get the prediction.
            left = length if policy == "oracle" else guess
            flight = Flight(prompt + left)
            chosen.flights.add(flight)
            records[i] = {"kind": spec.kind, "arrived": spec.at, "prompt_tokens": prompt, "predicted": guess,
                          "length": length, "worker": chosen.url}
            sequence = Sequence([1] * prompt, length, ignore_eos=True, arrived=spec.at,
                                owner=(i, flight, [None]))
            sequence.prefix, sequence.prefix_hit, records[i]["sequence"] = prefix, False, sequence
            worker.batcher.add(sequence)
        for w in pool:
            w.start_step(now)
    return records


def measures(records: list[dict]) -> dict:
    ttft = [r["first"] - r["arrived"] for r in records]
    total = [r["end"] - r["arrived"] for r in records]
    return {"ttft_p50": percentile(ttft, 50), "ttft_p95": percentile(ttft, 95),
            "total_p50": percentile(total, 50), "total_p95": percentile(total, 95),
            "total_p99": percentile(total, 99),
            "tokens_per_s": sum(r["length"] for r in records) / max(r["end"] for r in records),
            "predictor_error": statistics.mean(abs(r["predicted"] - r["length"]) for r in records)}


def validate(cost: CostModel) -> str:
    lines = ["| Rate | | Median first token (s) | Median total (s) | p95 total (s) | Tokens/s |", "|---" * 6 + "|"]
    for rate in (0.5, 1.0, 2.0):
        real, sim = [], []
        for seed in range(5):
            data = json.loads(Path(f"results/m3/continuous_rate{rate}_seed{seed}.json").read_text())
            total = [r["total"] for r in data["requests"]]
            real.append([data["summary"]["ttft_s"]["p50"], percentile(total, 50), percentile(total, 95),
                         data["summary"]["output_tokens_per_s"]])
            m = measures(simulate("round-robin", make_specs(30, rate, "mixed", seed), cost, workers=1))
            sim.append([m["ttft_p50"], m["total_p50"], m["total_p95"], m["tokens_per_s"]])
        for name, runs in (("real", real), ("simulated", sim)):
            a, b, c, d = (statistics.mean(column) for column in zip(*runs))
            lines.append(f"| {rate} | {name} | {a:.2f} | {b:.2f} | {c:.1f} | {d:.1f} |")
    return "\n".join(lines)


def compare(cost: CostModel, seeds: int, requests: int) -> str:
    names = ["round-robin", "least-connections", "least-queue", "load-aware", "oracle"]
    raw, lines = {}, []
    for surprise in (0.0, 0.5):
        for rate in (2.0, 3.0, 4.0):
            lines += [f"### {rate} requests/sec, {int(surprise * 100)}% of output lengths unpredictable", "",
                      "| Policy | Median first token (s) | p95 first token (s) | p95 total (s) | p99 total (s) | "
                      "p95 total against least connections |", "|---" * 6 + "|"]
            runs = {n: [measures(simulate(n, make_specs(requests, rate, "mixed", s, surprise), cost))
                        for s in range(seeds)] for n in names}
            raw[f"rate={rate},surprise={surprise}"] = runs
            base = [r["total_p95"] for r in runs["least-connections"]]
            for n in names:
                mean = {k: statistics.mean(r[k] for r in runs[n]) for k in runs[n][0]}
                # Paired by seed: the same requests arrive at the same times.
                change = [r["total_p95"] / b - 1 for r, b in zip(runs[n], base)]
                lines.append(f"| {n} | {mean['ttft_p50']:.2f} | {mean['ttft_p95']:.2f} | {mean['total_p95']:.1f} | "
                             f"{mean['total_p99']:.1f} | {100 * statistics.mean(change):+.0f}% ± "
                             f"{100 * statistics.stdev(change):.0f} |")
            lines.append("")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "simulated.json").write_text(json.dumps(raw))
    return "\n".join(lines)


# Conditions chosen after the first comparison showed little room for improvement.
SCENARIOS = {  # name: (requests/sec, simulator settings)
    "baseline": (3.0, {}),
    "one worker 3x slower": (2.0, {"slowdowns": (1.0, 1.0, 3.0)}),
    "small KV cache (2048 tokens)": (3.0, {"cache_tokens": 2048}),
    "batch limit 2": (1.5, {"max_batch": 2}),
}


def scenarios(cost: CostModel, seeds: int, requests: int) -> str:
    names = ["round-robin", "least-connections", "least-queue", "load-aware", "oracle"]
    lines, raw = [], {}
    for title, (rate, settings) in SCENARIOS.items():
        lines += [f"### {title}, {rate} requests/sec", "",
                  "| Policy | p95 first token (s) | p95 total (s) | p95 total against least connections |",
                  "|---" * 4 + "|"]
        runs = {n: [measures(simulate(n, make_specs(requests, rate, "mixed", s, 0.5), cost, **settings))
                    for s in range(seeds)] for n in names}
        raw[title] = runs
        base = [r["total_p95"] for r in runs["least-connections"]]
        for n in names:
            change = [r["total_p95"] / b - 1 for r, b in zip(runs[n], base)]
            lines.append(f"| {n} | {statistics.mean(r['ttft_p95'] for r in runs[n]):.2f} | "
                         f"{statistics.mean(r['total_p95'] for r in runs[n]):.1f} | "
                         f"{100 * statistics.mean(change):+.0f}% ± {100 * statistics.stdev(change):.0f} |")
        lines.append("")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "scenarios.json").write_text(json.dumps(raw))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--scenarios", action="store_true", help="conditions where routing may matter more")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--requests", type=int, default=200)
    args = parser.parse_args()
    cost = CostModel()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.validate:
        text, name = validate(cost), "validation.md"
    elif args.scenarios:
        head = (f"Simulated: 3 workers; 50% of output lengths unpredictable; {args.seeds} seeds of "
                f"{args.requests} requests.\n\n")
        text, name = head + scenarios(cost, args.seeds, args.requests), "scenarios.md"
    else:
        head = f"Simulated: 3 workers, each with its own GPU; {args.seeds} seeds of {args.requests} requests.\n\n"
        text, name = head + compare(cost, args.seeds, args.requests), "simulated.md"
    (OUT / name).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
