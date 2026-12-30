# Phase 2: the untrained model on held-out KernelBench tasks

| Measure | All (80 tasks) | Level 1 (32 tasks) | Level 2 (32 tasks) | Level 3 (16 tasks) |
| --- | --- | --- | --- | --- |
| Correct | 2.1% [0.4%, 3.8%] | 4.2% [1.0%, 8.3%] | 1.0% [0.0%, 3.1%] | 0.0% [0.0%, 20.6%] |
| fast_1 (faster than PyTorch) | 1.7% [0.4%, 3.3%] | 3.1% [0.0%, 7.3%] | 1.0% [0.0%, 3.1%] | 0.0% [0.0%, 20.6%] |
| fast_2 (over 2x faster) | 0.0% [0.0%, 4.5%] | 0.0% [0.0%, 10.9%] | 0.0% [0.0%, 10.9%] | 0.0% [0.0%, 20.6%] |
| Clearly faster (whole interval above 1x) | 1.2% [0.0%, 2.9%] | 3.1% [0.0%, 7.3%] | 0.0% [0.0%, 10.9%] | 0.0% [0.0%, 20.6%] |

Shares of all answers, failures included, with 95% intervals over tasks.

## Where answers stopped

| Stage | All | Level 1 | Level 2 | Level 3 |
| --- | --- | --- | --- | --- |
| no code | 70 | 11 | 37 | 22 |
| broke a rule | 1 | 1 | 0 | 0 |
| didn't compile | 119 | 61 | 40 | 18 |
| crashed | 39 | 16 | 16 | 7 |
| wrong answer | 6 | 3 | 2 | 1 |
| correct | 5 | 4 | 1 | 0 |

## Details

- Tasks with at least one correct answer: 5 of 80.
- Correct answers that are fully custom (90% or more of GPU time in their own kernels): 3 of 5. The others also use PyTorch's operations.
- Answers that pass on KernelBench's own inputs but fail on negative ones: 0. They count as wrong here, and KernelBench would count them as correct.

## Correct answers

| Task | Seed | Speedup [95% CI] | Own kernels | Notes |
| --- | --- | --- | --- | --- |
| 1/32 | 3 | 1.07x [1.06, 1.07] | 100% |  |
| 1/20 | 1 | 1.06x [1.06, 1.07] | 100% |  |
| 1/22 | 1 | 1.02x [1.02, 1.02] | 100% |  |
| 2/29 | 3 | 1.01x [0.98, 1.04] | 1% |  |
| 1/5 | 1 | 0.66x [0.66, 0.66] | 66% |  |

## Is the timing fair?

PyTorch's own model, scored as if it were an answer, on the tasks where the first Colab run came out below 0.9x. Each should be close to 1x.

| Task | Speedup [95% CI] |
| --- | --- |
| 1/12 Matmul_with_diagonal_matrices | 0.89x [0.87, 0.91] |
| 3/9 ResNet18 | 1.04x [0.98, 1.12] |
| 3/24 EfficientNetB2 | 0.96x [0.88, 1.05] |
| 3/32 ConvolutionalVisionTransformer | 0.91x [0.84, 1.06] |
| 3/34 VanillaRNNHidden | 1.02x [0.99, 1.08] |
| 3/35 LSTM | 1.00x [0.99, 1.05] |
| 3/36 LSTMHn | 0.99x [0.98, 1.00] |
| 3/37 LSTMCn | 0.95x [0.92, 1.04] |
| 3/39 GRU | 1.00x [0.95, 1.17] |
| 3/40 GRUHidden | 1.03x [1.00, 1.04] |
| 3/41 GRUBidirectional | 1.00x [0.98, 1.02] |
| 3/42 GRUBidirectionalHidden | 0.99x [0.93, 1.03] |
