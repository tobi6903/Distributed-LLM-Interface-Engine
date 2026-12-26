# Experiment log

## M2: first-come, first-served baseline
- **Ran:** `python -m bench.loadgen --rate {0.2,1.0} --requests 30 --workload mixed`, seed 0, Apple M1 GPU.
- **Saw:** at 1.0 req/s median time to first token rose from 0.44 s to 14.6 s. Time between tokens stayed near 38 ms, so the delay is queueing. Raw data: `results/`.
- **Found a flaw:** the first version of the load generator drew each request's length independently and produced no long requests in a run of 20. It now sends an exact share. The earlier results were discarded.
- **Next:** batching, then repeat with at least 5 runs per setting.

## M3: first attempt at the batching comparison (discarded)
- **What happened:** the lid was closed at 01:14 on battery and the Mac slept; 30 of 60 runs finished. Data kept in `results/m3_interrupted/`, not used.
- **Changes:** `bench/compare.py` now requires mains power, discards a run that spans sleep, and alternates between methods so drift does not favour any of them.

## M3: batching comparison
- **Ran:** `python -m bench.compare`: 4 methods x 3 rates x 5 seeds, on mains power. Raw data in `results/m3/`.
- **Expected:** continuous batching to improve both waiting time and throughput.
- **Saw:** first-token time improved greatly; output throughput did not (21.6 against 20.2 tokens/s at 1 req/s); long requests and inter-token time got worse.
- **Open question:** why throughput is far below the decode-only probe. Guesses, none tested: long prompts stalling the batch, the cost of copying cached keys each step, the GPU preparing new tensor shapes.
- **Next:** profile one busy run and time prefill, cache copying and decoding separately.

## M3 follow-up: why batching gave little extra throughput
Ran `python -m bench.profile trace|steps|ops|padding` on an M1 GPU, on battery (Low Power Mode off). Raw data in `results/profile/`.

**Where a busy run goes** (continuous, 1 req/s, seeds 0-2, second pass): decoding about 85-90% of wall time, prompt reading (prefill) 8-13%, idle and everything else under 5%.

**Why decoding is slow**
- Mean batch was 3.7-4.5, not 8, and almost all decode time was in steps holding a request longer than 192 tokens. Decode speed was about 24 tokens/s. The earlier probe (45) used a full batch and short contexts.
- A batch of 8 with one 768-token request and seven 64-token ones took as long per step as eight long ones (360 ms against 179 ms for eight short).

**Cost by operation** (all 24 layers, batch 8, 768 keys)
| Operation | Now | Alternative, timed on its own |
|---|---|---|
| Expanding keys for each query head, then attention | 145 + 16 ms | 10 ms, grouping query heads with no key copy |
| MLP | 92 ms | 19 ms, with a 2-D input |
| Output layer, including copy to CPU | 47 ms | 7 ms, with a 2-D input |

**My earlier guesses**
- Long prompts stalling the batch: real but minor (prefill 8-13%).
- Copying cached keys in the block cache: small (41 of 356 ms per step at batch 8, 768 tokens). The large copy is inside attention instead.
- New tensor shapes: minor (second pass about 5-7% faster).
- HTTP overhead: not a factor; a replay without it ran at the same speed.

**Not yet shown:** that the alternatives give the same output inside the engine, or how much end-to-end speed they gain. The M3 results describe the engine before any fix.

## M3 follow-up: fixes applied
- **Changes (`engine/model.py`):** query heads are grouped instead of copying keys; matrix inputs are flattened to 2-D.
- **A regression on the way:** single-request speed fell from about 28 to 17 tokens/s. Without the old key copy, attention received a cache slice with gaps in memory. An A/B run confirmed it; making the keys contiguous restored 27.6 tokens/s.
- **Checks:** all 40 tests pass, including token-for-token comparisons with Hugging Face and with single requests.

| Decode step, batch 8 | Before | After |
|---|---|---|
| 64-token context | 179 ms | 45 ms |
| 768-token context | 356 ms | 94 ms |

| Replay at 1 req/s, second pass, output tokens/s | Before | After |
|---|---|---|
| Continuous, seeds 0 / 1 / 2 | 21.7 / 22.1 / 21.6 | 33.4 / 42.3 / 42.1 |
| One at a time, seed 0 | 20.4 | 23.9 |

All on battery, Low Power Mode off. "Before" data is in `results/profile_before/`.

- **Still true:** one long request slows the whole batch (93 ms against 45 ms), mostly from copying its padded cache.
- **Next:** rerun `bench.compare`. Mean batch is now about 2 at 1 req/s, so add a higher rate to load the server fully.

## M3 rerun after the fixes
- **Ran:** `python -m bench.compare` at 0.5, 1 and 2 req/s, 4 methods x 5 seeds, mains power. 60/60 runs, no failed requests.
- **Saw:** continuous batching best on first token, total time and throughput at every rate. At 2 req/s: 57.5 against 23.7 tokens/s, p95 total 17.9 s against 52.2 s. Inter-token time 89 ms against 40 ms.
- **Learned:** the earlier "long requests pay for continuous batching" finding came from a slow engine, not from the batching method. Profile before explaining a benchmark.

## M4: killing a worker
- **First try:** 3 of 40 requests failed with 503, all in the first seconds. The gateway used workers that had registered but were still loading. Fixed: a new worker must pass a health check first.
- **Also found by tests:** a frozen worker was not handled, because failure was only watched for after its reply had started. Fixed.
- **Second try:** 40 of 40 completed; three moved mid-reply.

## M5: is there room for an adaptive router?
- **Built:** a simulator (`bench/simulate.py`) and an output-length predictor. Costs are fitted to timings from this Mac.
- **A trap avoided:** earlier load tests set `max_tokens` to the true reply length, which would hand a router the answer. The simulator gives every request the same cap (256).
- **Checked:** one simulated worker against the M3 real runs: totals within about 25%, throughput within 3%.
- **Saw:** the oracle beats least connections by 0-3% in p95 total time at 2-4 req/s, with 0% or 50% unpredictable lengths, a 3x slower worker, a 2048-token cache or a batch limit of 2.
- **Meaning:** the hypothesis (a workload-aware router clearly reduces tail latency) looks unlikely in this setup. Least connections already adapts, since slow or busy workers keep requests longer.
- **Limits:** the oracle is a simple rule with true lengths, not a proven upper bound. Simulated only. The extra conditions were chosen after seeing the first results.

## M5: is cache-aware routing worth building? (simulated)
- **Ran:** `python -m bench.prefix_sim`: 3 workers, 4 shared openings held per worker, openings of 200 or 1000 tokens, 8 or 64 distinct, 1.5 and 2.5 req/s, 10 seeds of 300 requests.
- **Bar, set before looking:** at least 10% better than least connections with the same caches.
- **Saw (cache-aware with slack 2):** median time to first token 4-70% lower, over the bar in 6 of 8 settings; p95 total time 12-26% lower with 1000-token openings, within 4% with 200-token ones. One of the two exceeds the bar in 7 of 8 settings.
- **Load matters:** ignoring load made p95 total up to 25% worse when 8 openings were popular. Following the cache needs a limit.
- **Limits:** simulation only. Prompt-reading cost is extrapolated beyond the lengths measured here (about 600 tokens). A cached opening is assumed usable at once and free apart from its memory. Workloads were chosen by me, and the slack values were compared after the fact.

## Prefix caching built
- **Built:** shared, reference-counted KV blocks with oldest-first eviction (`engine/blocks.py`); `cache-aware` routing, used by both gateway and simulator.
- **Checked:** replies match uncached ones token for token on CPU and Apple GPU.
- **Measured:** first token with a 1000-token opening, 745 ms read in full, 60 ms cached. The simulator had assumed 697 ms for the full read, so its costs hold to about 1000 tokens; at 2000 it assumes too little (1319 against 1773 ms).
- **Live check:** 3 workers, 8 requests with 2 openings: each opening stayed on one worker and about 70% of prompt tokens were reused.
- **Not measured:** the routing gain with several workers on real hardware. That needs separate GPUs.

## M5: confirmation of the pilot (simulated)
- **Plan written first:** [results/m5/confirmation_plan.md](results/m5/confirmation_plan.md): new settings, seeds 100-109, slack fixed at 2.
- **Ran:** `python -m bench.prefix_sim --confirm`. Results: [confirmation.md](results/m5/confirmation.md).
- **H1 held:** against least connections with the same caches, better on both measures in 10 of 10 settings (median first token 16-61% lower, p95 total 7-24% lower).
- **H2 failed:** always following the cache was 6% better in p95 total when openings were equally popular (and 3 ± 3% with 32 openings of 800 tokens at 3 req/s). In other settings the load limit helped, by up to 28%.
- **H3 held:** longer openings gave a larger p95 gain in 4 of 4 pairs.
- **Possible reason for H2, not tested:** with equal popularity no one worker is swamped, so the limit only costs cache hits. That suggests a limit that depends on how uneven demand is.

## M5: adaptive load limit (simulated)
- **Rule (designed by Claude at my request):** limit = 2 / (opening's share of recent requests x workers), between 2 and 8. Policy `cache-aware-adaptive`.
- **Method:** chosen from 4 versions on used seeds ([table](results/m5/adaptive_develop.md)); predictions [written first](results/m5/adaptive_plan.md); tested once on seeds 200-209 and new settings ([results](results/m5/adaptive_test.md)).
- **H4 failed narrowly:** p95 total up to 3 ± 4% worse than the fixed limit.
- **H5 held:** never more than 1% worse than ignoring load, and up to 53% better.
- **H6 failed:** at least 3% better than the fixed limit with equal demand in only 1 of 5 settings.
- **Conclusion:** for p95 total time it is about the same as the fixed limit (7% better to 3% worse). Median first token was lower in several settings, up to 32%; this was not one of the predictions. Not tuned further.

## M7: extensions
- **Built:** prompt-lookup speculative decoding, 8/4-bit weight storage, pipeline parallelism. Results in README and `results/m7/`.
- **Bug:** 4-bit passed its CPU test but produced `!!!!` on the Apple GPU: `>>` on unsigned bytes gave wrong values there (PyTorch 2.5.1). Fixed by masking; added a GPU test.
- **Saw:** squeezing activations to 8 bits between stages halves the data but changes replies (first difference after 27% of one 64-token reply). One prompt only, so not a general figure.
- **Saw:** 3 stages ran slightly faster than 2 (20.0 vs 18.6 tokens/s). Not investigated; may be noise.

## M7: Docker
- **Checked:** through the gateway container: reply, streaming, 401 without a key, 503 with the worker stopped, recovery about 22 s after restarting it. One worker only (Docker had 3.8 GB, shared with other containers), so failover between workers was not tested in containers.
- **Bug avoided:** a worker listening on 0.0.0.0 would have registered that as its address; it now registers its host name.
- **Unexplained:** 1-2 tokens/s in the container against 11-13 native CPU. Changing thread count did not help; a single matrix multiply was only about 1.6x slower. The host had over 6 GB in swap.
- **Follow-up, after removing the other containers:** still about 1.2 tokens/s (native CPU 9-12). A profile shows nearly all the extra time in matrix multiplies. `F.linear` alone is 6 to over 100 times slower in the container than natively, but pre-transposing the weights did not speed up the whole model (0.8 vs 0.9 tokens/s), so it is not the main cause.
- **Ruled out as the sole cause:** thread settings (0.6-1.6 tokens/s), size of weights in an isolated multiply test, other containers, and the native engine running alongside. **Not ruled out:** the Mac's own swapping (7.7 GB in use), which the container cannot see. To test: restart the Mac, run little else, measure again.

## Environment rebuilt
- The Miniconda install behind `.venv` was removed, so `.venv` was rebuilt on Python 3.10.7 (earlier results used 3.12).
- **Bug found:** on 3.10, `asyncio.wait_for` raises an error the server did not catch, so a timed-out request failed the wrong way. Fixed in `server/service.py`; the existing timeout test caught it.

## Container speed on Linux
- Codespaces, 4 cores, 16 GB, x86, CPU: 8.6 tokens/s native, 8.2 in the container (`bench/speed.py`, one run of each, median of 3). The image is not the cause of the Mac slowdown.

## Two follow-up tests, predictions written first
- **Adaptive limit, first token** (`results/m5/first_token.md`, simulated, seeds 300-309): H7 held (worst -2%); H8 failed (>=10% better in 2 of 5 equal-demand settings).
- **Speculative decoding, 24 prompts** (`results/m7/speculative_more.json`): S2 held (code edits 2.61x, copying 2.06x); S1 failed (21/24 identical on MPS float16; the 3 misses are near-ties and match on CPU float32); S3 failed narrowly (one prompt at 0.89x).
- **Same 24 prompts on a Linux x86 CPU** (run by the project owner): 24/24 identical; median speed-up 1.39x code edits, 1.17x copying, 0.70-1.00x elsewhere.
- **GPU repeat run** (`results/m7/speculative_more_run2.json`, on battery): medians within 0.03x of run 1 except question on a text (1.69x to 1.90x); the same 3 prompts differed; slowest prompt 0.94x (run 1: 0.89x), so S3 failed in run 1 only.

## Real GPUs: routing on 2 x Tesla T4 (run by the project owner on Kaggle)
- 30 runs of 200 requests, 0 failed (`results/gpu/`). G1 met as worded but within noise, G2 and G4 held, **G3 failed**.
- Reuse rose from 49% to 60-63% with no measurable latency change. The simulated 7-24% was not reproduced (different worker count, hardware and cache size).

## Final check
- The quantization test read its sample text from REPORT.md, which kept changing. The text is now frozen in `bench/eval_text.txt`; loss re-measured on it (3.772 / 3.778 / 4.001, was 3.755 / 3.760 / 3.981). Agreement with 16-bit unchanged.

## Sweep: what removes the cache-aware gain (`results/m5/sweep.md`, seeds 400-409)
- 22 settings, predictions first; P1-P5 all held. p95 gain 18% at base; about 0-2% when all openings fit, reading is 10x cheaper, openings are short or few. GPU-like setting +0%.
- GPU-like was designed knowing the real GPU result: an explanation that fits, not a test that proves it.

## Second GPU test prepared (`results/gpu/plan_long.md`), not yet run
- Openings about 2000 tokens, router assumes 4 per worker (`--remember`). Simulation of this setting: p95 total 4-14% lower depending on reading speed.
- Found while preparing it: the first GPU test's openings were about 800 tokens, not 600. Corrected in the report and noted in the plan.

## Second GPU test: run (`results/gpu/routing_long.md`)
- 2x T4, commit 6f46609, 30 runs, 0 failed. L1-L4 all held. p95 total -4% ± 4 (load 0.6), -8% ± 3 (load 0.85); first token -13% ± 13, -34% ± 29.
- Setting was chosen after the first result to favour the method. Both tests are reported.
