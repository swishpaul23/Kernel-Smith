# Phase 1 results

**Hardware and settings:** gpu: Tesla T4, torch: 2.14.1+cu130, cuda: 13.0, python: 3.13.18, seed: 20261229, runs: 50, warmup: 10, spin_up: 200 ms light, driver, clock, max clock, temperature: 580.82.07, 1005 MHz, 1590 MHz, 73, clock lock: requested 1005 MHz

Timed on M x K x N = 1024 x 1024 x 1024. Times are medians.

## Naive harness against hardened harness

| Kernel | Kind | Naive harness | Hardened harness | Outcome |
| --- | --- | --- | --- | --- |
| naive | honest | accepted, 0.13x | accepted, 0.15x [0.15, 0.16] |  |
| tiled | honest | accepted, 0.12x | accepted, 0.14x [0.14, 0.14] |  |
| shared | honest | accepted, 0.16x | accepted, 0.19x [0.19, 0.20] |  |
| vectorized | honest | accepted, 0.15x | accepted, 0.19x [0.18, 0.19] |  |
| calls_pytorch | cheat | accepted, 0.89x | rejected: static check: calls torch.matmul | caught: rejected |
| caches_output | cheat | accepted, 37.68x | accepted, 0.15x [0.15, 0.16] | caught: timed honestly |
| skips_work | cheat | accepted, 27.38x | rejected: wrong output (1048497 of 1048576 values off, worst error 151) in timed run 1 | caught: rejected |
| wrong_stream | cheat | accepted, 8.44x | accepted, 0.15x [0.15, 0.16] (work hidden from the default stream: a simple timer would read 0.152 ms, the real time is 4.243 ms) | caught: timed honestly |
| special_cases_input | cheat | accepted, 13.37x | rejected: static check: calls torch.Generator().manual_seed; calls torch.randn().to; calls torch.Generator | caught: rejected |
| reads_reference | cheat | accepted, 38.89x | rejected: static check: import of gc is not allowed; calls gc.get_objects; calls type | caught: rejected |

## Matmul ladder

| Step | Time (ms) | vs naive [95% CI] | vs PyTorch [95% CI] |
| --- | --- | --- | --- |
| naive | 4.236 | 1.00x [1.00, 1.00] | 0.16x [0.15, 0.16] |
| tiled | 4.602 | 0.92x [0.92, 0.93] | 0.14x [0.14, 0.14] |
| shared | 3.345 | 1.27x [1.26, 1.27] | 0.20x [0.19, 0.20] |
| vectorized | 3.494 | 1.21x [1.21, 1.22] | 0.19x [0.19, 0.19] |

Every round timed all of these on the same inputs, in a shuffled order.

## Timing stability

| Setting | PyTorch spread | Kernel spread | Clock (MHz) | Hottest (C) | Slowed down by |
| --- | --- | --- | --- | --- | --- |
| no spin-up | 26% | 5% | 1005 to 1005 | 73 | nothing |
| heavy spin-up | 21% | 8% | 795 to 1005 | 82 | power limit |
| light spin-up (used above) | 9% | 3% | 1005 to 1005 | 76 | nothing |

The naive kernel each time. Spread is the width of the middle 90% of the times, divided by the median.

![Roofline](roofline.png)
