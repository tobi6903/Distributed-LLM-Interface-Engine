# Distributed LLM Inference Engine: Plan

## Goal
A small serving system built from scratch (engine, batching, KV cache, scheduler, workers), used to answer one research question with measurements.

**Research question:** How far should a router favour a worker's cached prefix over balancing load?

**Hypothesis:** A limited preference for the worker holding the prefix beats both pure load balancing and always following the cache. The gain grows with the length of the shared prefix. This was formed after a pilot. On new settings (simulated), it beat load balancing everywhere, but did not always beat following the cache.

**Why the question changed:** the first question was whether a router that knows about reply lengths lowers tail latency. In simulation, even knowing every length exactly gained only 0-3% over least connections, so there was little to win. See [EXPERIMENTS.md](EXPERIMENTS.md).

## Rules
1. A box is ticked only when the feature runs and has a test.
2. Claim only ticked features. Replicas are not "model-parallel".
3. You should be able to explain every component. Write the final routing rule yourself.
4. Every number in the report comes from a script in this repository.

## Architecture
```
load generator -> API gateway -> scheduler -+-> worker 1 (batcher + engine + KV cache) -+-> SSE stream
                                            +-> worker 2 -------------------------------+
                                            +-> worker 3 -------------------------------+
                                  health checks, metrics
```

**Stack:** Python, PyTorch, asyncio, FastAPI over HTTP, pytest, Docker. Prometheus and Grafana are planned (M6), not yet used.
**Left out until needed:** Redis, Ray. **vLLM:** comparison baseline only.

## Milestones
Do them in order. Each one leaves a project you can describe.

### M1: Engine
- [x] Qwen2.5-0.5B loaded into our own model code
- [x] KV cache, greedy and sampling
- [x] Output matches Hugging Face
- [x] Baseline: tokens/sec, time to first token, memory

### M2: Serving
- [x] Streaming API (SSE), request validation, API key
- [x] Request queue, cancellation, timeouts
- [x] Load generator: arrival rate and prompt/output length mix

### M3: Batching and KV cache
- [x] Static, dynamic, then continuous batching
- [x] Block-based KV cache with memory tracking
- [x] Admission control and preemption when memory is full
- [x] Experiment: batching methods, throughput against latency

**Application checkpoint A:** "Built an LLM inference server with continuous batching and measured its performance."

### M4: Multiple workers
- [x] Three replicas, registration, health checks
- [x] Round robin, least connections, least queue length, load-aware
- [x] Failure detection, retry, reassignment, recovery
- [x] Rule for requests that fail midway through streaming (no duplicated text)

### M5: Cache-aware routing (the research)
- [x] Simulator calibrated with real timings, for cheap experiments
- [x] Output-length predictor
- [x] Prefix caching in the engine
- [x] Cache-aware router with a load limit (`slack`)
- [x] Pilot study in simulation: opening length, number of openings, load, slack
- [x] Adaptive load limit (designed with AI help), tested against the fixed `slack`: about the same p95 total time
- [x] Confirmation runs on workload settings and seeds not used in the pilot (two predictions held, one failed)
- [x] Comparison on real workers with separate GPUs (2 Tesla T4: no measurable gain with 800-token openings, 4-8% p95 with 2000-token openings)
- [ ] Simulator fitted to GPU timings and checked against that result

**Application checkpoint B:** "Built prefix caching and cache-aware routing, and studied in simulation how far a router should favour a cached prefix over balancing load." State that 7-24% is simulated; on two GPUs one test showed no gain and a second, with longer openings, 8% at the higher load.

### M6: Evidence
- [ ] Metrics dashboard
- [ ] Cloud GPU runs, with vLLM as a reference point
- [ ] Technical report and README with graphs
- [ ] Demo video: load, compare routing, kill a worker, recover

### M7: Extensions, pick by interest
- [x] Pipeline parallelism: layers split across processes (single request, one machine)
- [x] Quantization: 8-bit and 4-bit weight storage (saves memory, not time)
- [x] Speculative decoding by prompt lookup (greedy, single request)
- [x] Docker packaging: gateway and worker containers (CPU only, very slow on this Mac)

## Experiment design
| Item | Choice |
|---|---|
| Baselines | Least connections with the same prefix caches (main reference), round robin, always follow the cache, no prefix cache |
| Workloads | Prefix length, number of distinct prefixes and their popularity; mixed and bursty arrivals |
| Load | Low, near capacity, over capacity; also 10, 50, 100 and 200 concurrent requests where hardware allows |
| Metrics | Cache hit rate, p50/p95/p99 latency, time to first token, inter-token latency, total time, requests/sec, tokens/sec, utilization, memory, recovery time |
| Rigor | At least 5 runs each, fixed seeds, variance shown, sweep of the load limit |

## Risks
| Risk | Response |
|---|---|
| 8 GB M1 cannot hold much load | Small model, simulator, cloud GPUs for final runs |
| Three local workers share one chip | Use local runs for correctness only |
| Cloud cost | Set a budget before M6 |
| Gain does not appear on real hardware | Report it, and where the simulator differed |
| Application deadline arrives early | Submit with the last completed checkpoint, describe the rest as ongoing |

## Work habits
- Commit each working feature.
- Keep a short experiment log: what you ran, what you saw, what you changed.
