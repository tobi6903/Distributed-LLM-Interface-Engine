# How far should a router favour a cached prefix over balancing load?

*Draft technical report. Rewrite it in your own words, then delete the notes in italics.*

## Summary
I built a small LLM serving system from scratch: a Qwen2 decoder, a block-based KV cache with prefix sharing, continuous batching, and a router over several workers. On an Apple M1, continuous batching gave 2.4 times the output throughput of serving one request at a time. In simulation with three workers, sending requests to the worker that already held their shared prefix, unless it was overloaded, lowered 95th-percentile (p95) total latency by 7-24% against least-connections routing with the same caches. A fixed overload limit did not always beat simply following the cache, and a limit that adapted to prefix popularity performed about the same as the fixed one. On two real GPUs, a first test with prompts opening on about 800 tokens reused more cached text but **did not measurably improve latency**. A second test, designed afterwards with openings of about 2000 tokens, lowered p95 total latency by 8% ± 3 at the higher load (section 5.5).

## 1. Motivation
Many requests to a language model start with the same text, such as a system prompt. A worker that has already read that text can skip it. Sending every such request to the same worker saves work but can overload it, while spreading requests evenly loses the saving. This report asks how much preference the cached worker should get.

The project began with a different question: would a router that knew how long each reply would be reduce tail latency? A simulation showed little to gain (section 5.2), so the question changed.

## 2. System
```
client -> gateway (routing, health checks, retry) -> worker: queue -> scheduler -> model + KV cache
```

| Part | What it does |
|---|---|
| Model | Qwen2.5-0.5B-Instruct, decoder written from scratch in PyTorch; output checked against Hugging Face |
| KV cache | 16-token blocks, shared by reference count, unused cached blocks dropped oldest first |
| Scheduler | Static, dynamic or continuous batching; when memory runs out the newest request is paused and later recomputed |
| Server | OpenAI-style API with token streaming, API key, queue limit, timeouts, cancellation |
| Gateway | Several routing policies; a failed worker's requests continue on another from the tokens already delivered |

The workers are full copies of the model (data-parallel). A separate experimental mode splits the layers across processes for a single request (pipeline parallelism); it is not used by the server or the routing experiments.

**Correctness.** Tests check that batched, resumed and prefix-cached requests produce the same tokens as single requests under greedy decoding. The batching and caching tests run on both CPU and GPU with short replies. That is not a guarantee: with 16-bit weights on a GPU, rounding can flip a near-tie between two tokens, as happened in 3 of 24 speculative decoding runs. Router tests kill and freeze real worker processes. In one live run with three workers, 40 of 40 requests completed at full length although a busy worker was killed.

## 3. Method
**Workload.** Random (Poisson) arrivals. A mix of 80% short requests (10-40 prompt words, 8-32 output tokens) and 20% long ones (200-600 words, 128-256 tokens). Output lengths are fixed in advance so that methods can be compared. The workload is synthetic.

**Hardware.** Apple M1, 8 GB, unless stated otherwise (sections 4.6 and 5.5). Load tests ran on mains power; the timings used to fit the simulator were taken on battery.

**Simulator.** The real scheduler and router code run unchanged; only the model is replaced by a cost model fitted to measured timings. Each simulated worker has its own GPU. Against real single-worker runs:

| Requests/sec | | Median first token (s) | Median total (s) | p95 total (s) | Tokens/s |
|---|---|---|---|---|---|
| 0.5 | real / simulated | 0.31 / 0.16 | 1.50 / 1.19 | 12.2 / 11.0 | 24.0 / 24.0 |
| 1.0 | real / simulated | 0.18 / 0.17 | 1.43 / 1.40 | 12.9 / 13.3 | 41.2 / 41.0 |
| 2.0 | real / simulated | 0.31 / 0.23 | 2.54 / 2.13 | 17.9 / 16.7 | 57.5 / 58.8 |

Throughput matched within 3% and total times within about 25%. **First-token time was less accurate, up to about half the real value**, so simulated first-token results deserve less weight than total-time results. The validation used one worker without prefix caching.

## 4. Single-worker results (measured)

### 4.1 Batching
Batch limit 8, 30 requests per run, mean of 5 seeds, 2 requests/sec.

| Method | Median first token | p95 total | Output tokens/s | Median time between tokens |
|---|---|---|---|---|
| One at a time | 21.4 s | 52.2 s | 23.7 | 40 ms |
| Static | 9.5 s | 23.9 s | 39.3 | 64 ms |
| Dynamic | 10.8 s | 26.3 s | 38.7 | 60 ms |
| Continuous | 0.3 s | 17.9 s | 57.5 | 89 ms |

Continuous batching was best on first token, total time and throughput at all three rates tested (0.5, 1 and 2). Its cost is a longer gap between tokens under load. With 30 requests per run, a p95 value rests on one or two requests.

![Output throughput against arrival rate: continuous batching is highest and one at a time stays near 23 tokens per second](figures/batching_throughput.svg)

![p95 total time against arrival rate: continuous batching is lowest at every rate](figures/batching_latency.svg)

### 4.2 A wrong first result
The first comparison showed continuous batching barely improving throughput and making long requests slower. Profiling showed the cause was my model code, not the batching method:

- attention copied the cached keys once per query head;
- some matrix inputs had a shape that the Apple GPU handled slowly.

After fixing both, a decoding step with 8 requests fell from 179 to 45 ms (64-token context) and from 356 to 94 ms (768 tokens), and the trade-off disappeared. The fix briefly slowed single requests from about 28 to 17 tokens/s, because the cache slice was no longer contiguous in memory; the benchmark caught it.

### 4.3 Prefix caching
Time to first token on an idle worker:

| Shared prefix | Read in full | Cached |
|---|---|---|
| 250 tokens | 186 ms | 51 ms |
| 500 tokens | 354 ms | 53 ms |
| 1000 tokens | 745 ms | 60 ms |
| 2000 tokens | 1773 ms | 66 ms |

The simulator's cost for a full read was close up to 1000 tokens (697 ms against 745) and too low at 2000 (1319 against 1773).

![Time to first token by opening length: full reads grow from 186 to 1773 ms while cached reads stay near 50 to 66 ms](figures/prefix_cache.svg)

### 4.4 CPU and GPU
One request on the same Apple M1.

| Device | First token | Tokens/s | Weights | KV cache per 1024 tokens |
|---|---|---|---|---|
| CPU, 32-bit | 148 ms | 14.5 | 1.98 GB | 25 MB |
| Apple GPU, 16-bit | 47 ms | 27.6 | 0.99 GB | 13 MB |

### 4.5 Extensions (single request, not used by the server)
- **Speculative decoding** (drafts copied from earlier text), 24 prompts, predictions written first. Median speed-up on the Apple GPU ranged from 2.6x for code edits to none for open questions and translation. On a Linux CPU it ranged from 1.4x to 0.7x, a slowdown. Output matched ordinary decoding on 21 of 24 prompts on the GPU (the other 3 were near-ties) and on all 24 on the CPU.
- **Quantization:** 8-bit weights cut memory from 0.99 to 0.63 GB with the same next word 97% of the time; 4-bit cut it to 0.46 GB with 73%. Both were slower, down to 13 and 7 tokens/s from 24.
- **Pipeline parallelism:** with 2 stages the largest process held 0.63 GB instead of 0.99, and speed fell from 27 to 19 tokens/s on one machine.

### 4.6 Containers (CPU)
On Linux x86 the container ran at 8.2 tokens/s against 8.6 without it. On the Mac it ran at about 1-2 against 11-13; the cause was not established.

## 5. Routing results (simulated, except 5.5)

### 5.1 Routing matters
Round robin had 7-10% higher p95 total time than least connections, and about three times the p95 total time when one of three workers was 3 times slower.

### 5.2 Knowing reply lengths gains little
An "oracle" router that knew every reply's true length was compared with least connections. It improved p95 total time by 0-3%, within the variation between seeds, across loads of 2-4 requests/sec, a slow worker, a small cache and a small batch limit. The oracle is a simple rule, not a proven upper bound, but it suggested that there was little to win.

### 5.3 Cache-aware routing
**Rule.** Send a request to a worker holding its prefix unless that worker has more than 2 requests beyond the least busy one; otherwise use least connections.

The value 2 came from a pilot. Predictions were then written down and tested on new settings and new seeds (10 seeds of 300 requests).

| Prediction | Outcome |
|---|---|
| Better than least connections with the same caches on median first token and p95 total | Held in 10 of 10 settings: first token 16-61% lower, p95 total 7-24% lower |
| Never more than 2% worse in p95 total than always following the cache | **Failed:** 6% worse when all prefixes were equally popular |
| Larger p95 gain with 800-token prefixes than with 400 | Held in 4 of 4 pairs |

![Simulated change in p95 total time for ten settings, all between 7 and 24 percent faster than least connections](figures/routing_confirmation.svg)

*The graph shows the comparison with least connections only, not the failed prediction against always following the cache.*

### 5.4 An adaptive limit
To address the failure, the limit was made to depend on a prefix's share of recent requests: `2 / (share x workers)`, kept between 2 and 8. The version was chosen on seeds already used, predictions were written, and it was tested once on new seeds and settings.

| Prediction (p95 total) | Outcome |
|---|---|
| Never more than 2% worse than the fixed limit | **Failed narrowly:** 3% (± 4) worse in one setting |
| Never more than 2% worse than always following the cache | Held: at most 1% worse, up to 53% better |
| At least 3% better than the fixed limit when prefixes are equally popular | **Failed:** 1 of 5 settings |

Median first-token time was lower than with the fixed limit in several settings, by up to 32%. This had not been predicted, so it was tested separately: predictions written first, new seeds and 14 new settings.

| Prediction (median first token) | Outcome |
|---|---|
| Never more than 2% worse than the fixed limit | Held: 2-41% lower in all 14 settings |
| At least 10% better with 8 or 12 equally popular prefixes | **Failed:** 2 of 5 settings |

So the adaptive limit shortened the median wait in simulation, by an amount that depends strongly on the setting. The 95th-percentile first-token time showed no clear change.

### 5.5 Two real GPUs (measured)
Two workers, each on its own Tesla T4 (Kaggle), one gateway on the same machine. 200 requests after one of 32 openings of about 800 tokens; arrival rates of 0.6 and 0.85 of the measured capacity; 5 seeds; a fresh start for every run. Predictions were written before any GPU run ([plan](results/gpu/plan.md)). All 30 runs completed without a failed request.

At the higher load, against least connections:

| Policy | Prompt tokens reused | Median first token | p95 total |
|---|---|---|---|
| Least connections | 49% | 0.13 s | 10.3 s |
| Cache-aware | 60% | -2% ± 8 | -1% ± 3 |
| Adaptive | 63% | +0% ± 7 | +0% ± 2 |

| Prediction | Outcome |
|---|---|
| Cache-aware has lower median first-token time at both loads | Met as worded (-2% at both), but within the noise: **no measurable gain** |
| Cache-aware never more than 5% worse in p95 total | Held |
| Cache-aware at least 5% better in p95 total at the higher load | **Failed:** 1% |
| Adaptive never more than 5% worse than the fixed limit | Held |

Likely reasons, not tested on the GPUs (section 5.6 explores them in simulation): these GPUs read an 800-token opening quickly; least connections already reused 49% of prompt tokens, leaving less to gain; and capacity was estimated from a short burst, so the workers may have been less loaded than intended. This was also two workers, not the three simulated, so it does not test the same settings. The simulator's costs were fitted to an Apple M1, and its gains should not be assumed to carry over to other hardware.

[Full table](results/gpu/routing.md)

**Second test.** Designed after seeing the first result, to make reading the opening expensive and cache misses common: openings of about 2000 tokens, the router assuming 4 openings per worker instead of 8, everything else unchanged. Predictions were written before the run ([plan](results/gpu/plan_long.md)); 30 runs, no failed requests. Cache-aware against least connections:

| Load | Prompt tokens reused | Median first token | p95 total |
|---|---|---|---|
| 0.6 | 34% to 46% | -13% ± 13 | -4% ± 4 |
| 0.85 | 34% to 44% | -34% ± 29 | -8% ± 3 |

| Prediction | Outcome |
|---|---|
| At least 8 points more prompt tokens reused at both loads | Held: +13, +9 |
| Median first token at least 10% lower at both loads | Held: 13%, 34% (wide intervals) |
| p95 total at least 5% lower at the higher load | Held: 8% |
| p95 total never more than 5% worse | Held |

Simulating this setting beforehand, with reading speeds from 1x to 0.1x of the M1's, gave 30% to about 46% reuse and 4-14% lower p95 total; the measured values fall in or near those ranges. The two tests changed both opening length and the router's assumption, so they do not show which mattered. Each was run once.

![Change in p95 total time on two real GPUs](figures/real_gpus.svg)

[Full table](results/gpu/routing_long.md)

### 5.6 When does the gain appear? (simulated)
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

## 6. Limitations
- **The 7-24% gain is simulated only.** On real GPUs one test showed no gain and a second, chosen to favour the method, showed 4-8% in p95 total time. The simulator does not model network delay, shared hardware or failures, and assumes a cached prefix is usable as soon as it has been read.
- One small model. The GPU test used two workers on one machine.
- Synthetic workload that I chose. Real traffic may differ in prefix lengths, popularity and arrival pattern.
- Prompt-reading cost beyond about 1000 tokens is underestimated.
- The gateway is a single point of failure.
- A prefix cache shared between users can let response time hint at what others have sent.

## 7. Related work
*Read each source before citing it, and add what you learn. Do not cite anything you have not read.*

- Orca (Yu et al., OSDI 2022): scheduling at the level of single decoding steps, the basis of continuous batching.
- vLLM and PagedAttention (Kwon et al., SOSP 2023): block-based KV cache memory.
- SGLang (Zheng et al., 2024): reuse of shared prefixes between requests.

Cache-aware routing already appears in existing serving systems. This project does not claim to have invented it; it implements it and measures when a load limit helps.

## 8. Next steps
1. Fit the simulator to the GPU's timings and check whether it then predicts the real result.
2. Separate the effects of opening length and the router's memory, and test three or more GPUs, with vLLM as a reference point.
3. Use real request traces in place of the synthetic workload.

## Reproducing
| Result | Command |
|---|---|
| Tests | `python -m pytest` |
| Graphs | `python -m bench.plots` |
| Batching | `python -m bench.compare` |
| Prefix timings | `python -m bench.profile prefix` |
| Simulator check | `python -m bench.simulate --validate` |
| Reply-length oracle | `python -m bench.simulate` and `--scenarios` |
| Cache-aware routing | `python -m bench.prefix_sim` and `--confirm` |
| Adaptive limit | `python -m bench.adaptive_limit develop`, then `test` |
| One factor at a time | `python -m bench.sweep` |
| Extensions | `python -m bench.extensions`, `python -m bench.speculative_more` |
| Container speed | `python -m bench.speed` |
| Real GPUs | Kaggle notebooks: [first](notebooks/kaggle_gpu_routing.ipynb), [second](notebooks/kaggle_gpu_long.ipynb) |

Raw data is in `results/`. A chronological log, including mistakes, is in [EXPERIMENTS.md](EXPERIMENTS.md).

## AI assistance
*Required: replace this with an accurate statement that follows each university's policy.* Facts to start from: Claude (Anthropic) wrote most of the code, designed and ran the experiments, designed the adaptive load limit and drafted this report, at my direction.
