2 workers, Tesla T4, one worker finishes 2.00 requests/sec. Changes are paired by seed, 95% intervals.

| Load | Policy | Median first token (s) | p95 total (s) | Prompt tokens reused | Failed | First token vs reference | p95 total vs reference |
|---|---|---|---|---|---|---|---|
| 0.6 | least-connections | 0.24 | 9.9 | 34% | 0 | +0% ± 0 | +0% ± 0 |
| 0.6 | cache-aware | 0.21 | 9.5 | 46% | 0 | -13% ± 13 | -4% ± 4 |
| 0.6 | cache-aware-adaptive | 0.21 | 9.5 | 48% | 0 | -16% ± 11 | -4% ± 4 |
| 0.85 | least-connections | 0.76 | 12.0 | 34% | 0 | +0% ± 0 | +0% ± 0 |
| 0.85 | cache-aware | 0.45 | 11.1 | 44% | 0 | -34% ± 29 | -8% ± 3 |
| 0.85 | cache-aware-adaptive | 0.36 | 11.1 | 48% | 0 | -40% ± 32 | -7% ± 9 |

- **L1 held:** extra prompt tokens reused, points: +13%, +9%.
- **L2 held:** median first-token change at each load: -13%, -34%.
- **L3 held:** p95 total change at the higher load: -8%.
- **L4 held:** worst p95 total change: -4%.
