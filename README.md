# Distributed LLM Inference Engine

A small LLM serving system built from scratch, to study routing in distributed inference.
See [ROADMAP.md](ROADMAP.md) for the plan. The draft technical report is in [REPORT.md](REPORT.md).

## Research question
**How far should a router favour a worker's cached prefix over balancing load?**

Sending a request to the worker that already holds its opening saves reading it again, but can overload that worker. In simulation, on settings chosen and predictions written before running (on [two real GPUs](#real-gpus), a first test showed no latency gain and a second, with longer prompts and tighter caches, showed a smaller one):

- A limited preference beat least connections with the same caches in all 10 settings: median time to first token 16-61% lower, p95 total time 7-24% lower.
- The gain was larger with longer openings.
- It did **not** always beat simply following the cache: with equally popular openings, ignoring load was 6% better.

Details: [confirmation results](results/m5/confirmation.md). The test on separate GPUs is described [below](#real-gpus).

A limit that adapts to each opening's popularity (`cache-aware-adaptive`) was then tested the same way. Its p95 total time was about the same as the fixed limit (7% better to 3% worse), so two of its three predictions failed. See [results](results/m5/adaptive_test.md). Its median first-token time was 2-41% lower than the fixed limit's in a later simulated test ([results](results/m5/first_token.md)).

The project first asked whether knowing reply lengths would help a router. In simulation even perfect knowledge gained only 0-3% over least connections, so the question changed.

**Status:** milestones M1 (engine), M2 (serving), M3 (batching, block-based KV cache) M4 (multiple workers) and M7 (extensions) are complete. M5 (cache-aware routing) has its GPU test; fitting the simulator to GPUs is open, as are parts of M6 (dashboard, vLLM comparison, demo video). The tests check the output against Hugging Face on CPU, and Apple GPU output against CPU.

## Baseline
Apple M1, 8 GB, one request, 41-token prompt, 64 new tokens, median of 3 runs (`python -m scripts.benchmark`).

| Device | Time to first token | Tokens/sec | Weights | KV cache per 1024 tokens |
|---|---|---|---|---|
| CPU, float32 | 134 ms | 14.7 | 1.98 GB | 25 MB |
| Apple GPU, float16 | 52 ms | 27.9 | 0.99 GB | 13 MB |

A later rerun, after the performance fixes, gave CPU 148 ms and 14.5 tokens/s, Apple GPU 47 ms and 27.6 tokens/s.

## Layout
- `engine/model.py`: Qwen2 decoder
- `engine/kv_cache.py`: preallocated key-value cache for a single request
- `engine/blocks.py`, `engine/runner.py`: block-based cache and batched model passes
- `engine/scheduler.py`: static, dynamic and continuous batching, admission and preemption
- `engine/sampling.py`: greedy, temperature, top-k, top-p
- `engine/generator.py`: token-by-token generation
- `server/`: request queue and streaming API (one worker)
- `gateway/`: routing, health checks and failure recovery across workers
- `bench/simulate.py`: multi-worker simulator; `gateway/adaptive.py`: unused slot for a length-based policy
- `bench/loadgen.py`: load generator
- `engine/speculative.py`, `engine/quantize.py`, `engine/pipeline.py`: extensions
- `Dockerfile`, `compose.yaml`: containers
- `notebooks/`: GPU experiment for Kaggle; `DEMO.md`: demo script
- `tests/`, `scripts/`, `results/`

## Setup
Python 3.10 or newer. The measurements in this README were taken with 3.12.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
The model is `Qwen/Qwen2.5-0.5B-Instruct` (about 1 GB). Download it once:

```bash
huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct --local-dir models/qwen2.5-0.5b-instruct
```

```bash
python -m pytest
python -m scripts.chat "What is a KV cache?"
python -m scripts.benchmark
```

## Serving
```bash
python -m server
```
Set `ENGINE_API_KEY` to require `Authorization: Bearer <key>`. The server listens only on this machine by default.

- `POST /v1/chat/completions`: OpenAI-style, with `"stream": true` for server-sent events
- `GET /health`: queued and running request counts

```bash
python -m bench.loadgen --rate 1.0 --requests 30 --workload mixed --out results/run.json
```

## First load test (M2: one request at a time, no batching)
Apple M1 GPU, 30 requests (24 short, 6 long), fixed output lengths, one run per rate, seed 0. A single run each, so treat the figures as indicative.

| Arrival rate | Median time to first token | p95 time to first token | Output tokens/sec |
|---|---|---|---|
| 0.2 requests/sec | 0.44 s | 3.2 s | 7.3 |
| 1.0 requests/sec | 14.6 s | 25.1 s | 22.2 |

At 1 request/sec the server cannot keep up, and short requests wait behind long ones. M3 (batching) targets this.

## Batching comparison (M3)
Apple M1 GPU on mains power, batch limit 8, 30 requests per run (24 short, 6 long), mean of 5 seeds, no failed requests. Spreads are in [results/m3/summary.md](results/m3/summary.md). Reproduce with `python -m bench.compare`.

At 2.0 requests/sec:

| Method | Median first token | p95 first token | Median total, short | Median total, long | p95 total | Output tokens/sec |
|---|---|---|---|---|---|---|
| One at a time | 21.4 s | 51.1 s | 27.8 s | 29.9 s | 52.2 s | 23.7 |
| Static | 9.5 s | 19.8 s | 12.6 s | 19.3 s | 23.9 s | 39.3 |
| Dynamic | 10.8 s | 19.7 s | 11.3 s | 20.3 s | 26.3 s | 38.7 |
| Continuous | 0.3 s | 1.4 s | 2.2 s | 16.1 s | 17.9 s | 57.5 |

- Continuous batching gave about 2.4 times the output throughput of one-at-a-time serving, and about a third of its p95 total time.
- It was best on waiting time, total time and throughput at all three rates.
- Its cost: tokens arrive further apart under load (89 ms against 40 ms one at a time).

**Limits:** one laptop, one 0.5B model, 30-request runs.

### An earlier result that was wrong
A first comparison, on a slower engine, showed continuous batching barely improving throughput and making long requests slower. Profiling traced this to inefficient model code (key copies in attention, and input shapes that the Apple GPU handles badly). After the fixes, that trade-off disappeared. Details are in [EXPERIMENTS.md](EXPERIMENTS.md); the old data is in `results/m3_before_fix/` (at rates 0.25, 0.5 and 1.0).

## Multiple workers (M4)
```bash
python -m gateway.cluster --workers 3 --policy least-connections
```
The gateway listens on port 8000 and offers the same chat API. Policies: `round-robin`, `least-connections`, `least-queue`, `load-aware`. Workers are full replicas of the model (data-parallel).

**Failures:** a worker is used only after it passes a health check. If it crashes or freezes, its requests move to another worker. A client never receives the same text twice: the next worker continues after the tokens already delivered. With temperature 0 the reply is expected to be unchanged (on a GPU with 16-bit weights, rounding can flip a near-tie); with sampling it remains a valid continuation but may differ.

**Live check:** three workers, 40 requests at 1 req/s, one busy worker killed. All 40 completed at full length, including three that were mid-reply (`results/m4_kill_worker.json`). This checks behaviour, not speed: the three workers share one GPU.

**Limits:** the gateway itself is a single point of failure, and it has no queue of its own.

## Routing study, simulated (M5)
`python -m bench.simulate` runs the real scheduler with a cost model in place of the GPU. Against real single-worker runs its total times are within about 25% and throughput within 3% ([validation](results/m5/validation.md)). Multi-worker results are simulation only.

**Finding so far:** an "oracle" that knows every reply's true length improved p95 total time by only 0-3% over least connections, within the variation between seeds. This held with a slow worker, a small cache and a small batch limit. Round robin was clearly worse. Tables: [main](results/m5/simulated.md), [other conditions](results/m5/scenarios.md).

**Cache-aware routing (multi-worker results are simulated):** when requests share an opening, routing to a worker that holds it, unless it is overloaded, beat least connections with the same caches. With 1000-token openings p95 total time was 12-26% lower; with 200-token openings mainly the median time to first token improved. See [results](results/m5/prefix.md).

### When the gain appears
Cache-aware routing against least connections, one factor changed at a time from a base of 3 workers, 4 openings kept each, 16 openings of 600 tokens, 2.5 requests/sec. Predictions written first ([plan](results/m5/sweep_plan.md)); all five held. [Full table](results/m5/sweep.md).

| Change | p95 total time |
|---|---|
| Base setting | 18% faster |
| Each worker keeps 16 openings (all of them) | 2% faster |
| Prompt reading 10 times cheaper | 1% faster |
| Openings of 150 / 1200 tokens | 2% / 25% faster |
| Only 4 different openings | 2% slower |
| GPU-like: 2 workers, big caches, fast reading | no change |

The gain needs both things: ordinary routing often missing the cache, and each miss being expensive. Removing either removes nearly all of it. This is consistent with the first two-GPU result, but the GPU-like setting was chosen after seeing that result and keeps the M1's decoding speed, so it does not prove the cause.

![Simulated change in p95 total time when one factor is varied: the gain disappears with large caches, fast reading or few openings](figures/routing_sweep.svg)

## Prefix caching
```bash
python -m gateway.cluster --workers 3 --policy cache-aware --prefix-cache
```
Requests that start the same way share cached blocks. The router sends requests with the same system message to the same worker, unless that worker has more than 2 requests beyond the least busy one.

Time to first token on an idle M1 (`python -m bench.profile prefix`):

| Shared opening | Read in full | Cached |
|---|---|---|
| 250 tokens | 186 ms | 51 ms |
| 500 tokens | 354 ms | 53 ms |
| 1000 tokens | 745 ms | 60 ms |
| 2000 tokens | 1773 ms | 66 ms |

Cached and uncached replies match token for token in the tests. Off by default. Sharing a cache between users lets response time hint at what others have sent, so a multi-user service should separate caches per user or organisation.

## Extensions (M7)
Single-request features on an Apple M1, on battery. They are not yet part of the server or gateway. Reproduce with `python -m bench.extensions speculative|quantize|pipeline`.

**Speculative decoding** (`engine/speculative.py`): drafts are copied from earlier text and checked in one pass.

| Task | Ordinary | Speculative |
|---|---|---|
| Rewrite code | 25.2 tokens/s | 74.5 tokens/s |
| Repeat text | 23.7 | 55.8 |
| Open question | 26.9 | 27.0 |

![Speculative decoding: about 3 times faster rewriting code, 2 times repeating text, no gain on an open question](figures/speculative.svg)

On 24 further prompts, with predictions written first (`results/m7/speculative_plan.md`), on battery:

| Kind (4 prompts each) | Median speed-up | Same output as ordinary |
|---|---|---|
| Code edit | 2.61x | 4/4 |
| Copying | 2.06x | 4/4 |
| Question on a given text | 1.69x | 4/4 |
| Summary | 1.24x | 4/4 |
| Open question | 1.00x | 3/4 |
| Translation | 0.95x | 2/4 |

The three differing replies split where the top two tokens scored within 0.006 of each other: 16-bit rounding on the GPU. On CPU in 32-bit, both methods matched on all three. The prediction of identical output on the GPU failed, as did "never below 0.9x" (one translation ran at 0.89x).

A second GPU run repeated these closely: code edit 2.62x, copying 2.06x, question on a text 1.90x, summary 1.25x, translation 0.97x, open question 0.99x. The same three prompts differed. No prompt fell below 0.94x, so the single 0.89x in the first run did not repeat.

The same 24 prompts on a Linux CPU (Codespaces, x86, 32-bit) gave identical output on all 24, but a much smaller gain and often a loss:

| Kind | Apple M1 GPU | Linux CPU |
|---|---|---|
| Code edit | 2.61x | 1.39x |
| Copying | 2.06x | 1.17x |
| Question on a given text | 1.69x | 1.00x |
| Summary | 1.24x | 0.74x |
| Translation | 0.95x | 0.75x |
| Open question | 1.00x | 0.70x |

So whether it is worth turning on depends on the hardware, not only on the text. A likely reason, not measured, is that checking several tokens at once costs the GPU little more than one, while on the CPU each extra token adds real time.

**Quantization** (`engine/quantize.py`): saves memory and costs speed, since weights are expanded before each multiply.

| Weights | Memory | Next-word loss (lower is better) | Same next word as 16-bit | Tokens/s |
|---|---|---|---|---|
| 16-bit | 0.99 GB | 3.772 | 100% | 24.0 |
| 8-bit | 0.63 GB | 3.778 | 97% | 13.0 |
| 4-bit | 0.46 GB | 4.001 | 73% | 6.8 |

![Quantization at 16, 8 and 4 bits: memory falls, agreement with 16-bit and speed fall too](figures/quantization.svg)

**Pipeline parallelism** (`engine/pipeline.py`): each process holds some of the layers. On one machine it is slower; the gain is that no process needs the whole model.

| Setup | Tokens/s | Weights in largest process | Sent per token | Same reply |
|---|---|---|---|---|
| One process | 26.7 | 0.99 GB | - | - |
| 2 stages | 18.6 | 0.63 GB | 3.1 KB | yes |
| 3 stages | 20.0 | 0.51 GB | 6.0 KB | yes |
| 2 stages, 8-bit hand-off | 21.6 | 0.63 GB | 1.7 KB | no: differed after 27% |
| 2 stages, 5 ms per hop | 16.9 | 0.63 GB | 3.1 KB | yes |

## Docker
One image runs both the gateway and the worker. The model is mounted from `./models`, not copied into the image.

```bash
ENGINE_API_KEY=choose-a-key docker compose up --build
```

The API is then at `http://127.0.0.1:8090` (change with `GATEWAY_PORT`). Each worker needs about 2.1 GB of memory.

**Containers run on CPU only, and on an 8 GB M1 they are very slow:** about 1-2 tokens/s, against 11-13 for native CPU at the same time. The cause is not established; the Mac was swapping heavily. Use the containers to show packaging, not for benchmarks.

On a Linux machine (GitHub Codespaces, 4 cores, 16 GB, x86) the same image ran at 8.2 tokens/s against 8.6 without a container (`python -m bench.speed`), about 5% slower. So the large slowdown above is specific to the Mac setup.

![CPU speed with and without a container: far slower in the container on the Mac, about 5 percent slower on Linux](figures/containers.svg)

## Real GPUs
Two workers on two Tesla T4s (Kaggle), against least connections, predictions written before each run.

| Test | Load | Prompt tokens reused | Median first token | p95 total |
|---|---|---|---|---|
| 1: openings of about 800 tokens | 0.6 | 49% to 61% | -2% ± 5 | +0% ± 2 |
| 1 | 0.85 | 49% to 60% | -2% ± 8 | -1% ± 3 |
| 2: openings of about 2000 tokens | 0.6 | 34% to 46% | -13% ± 13 | -4% ± 4 |
| 2 | 0.85 | 34% to 44% | -34% ± 29 | -8% ± 3 |

The first test found **no measurable gain**. The second was designed afterwards to make reading the opening expensive and cache misses common, and all four of its predictions held. Its gain is clearest in p95 total time at the higher load; the other intervals are wide or reach zero. Both are reported: the gain depends on the workload, and on real GPUs it was smaller than the 7-24% simulated for other settings.

![Change in p95 total time on two real GPUs: about zero with short openings, 4 to 8 percent faster with long ones](figures/real_gpus.svg)

Results: [first](results/gpu/routing.md), [second](results/gpu/routing_long.md). Predictions: [first](results/gpu/plan.md), [second](results/gpu/plan_long.md). Notebooks: [first](notebooks/kaggle_gpu_routing.ipynb), [second](notebooks/kaggle_gpu_long.ipynb).
