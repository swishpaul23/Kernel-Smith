# KernelSmith

Can a small open language model learn to write fast GPU kernels? Scores come only
from running the code, so the first piece is a harness that is hard to fool.

**Status:** Phase 1 (harness and matmul ladder) and Phase 2 (baseline) are done.

## Phase 2 results

How well does Qwen3.5-9B write kernels before any training? It answered 80 held-out
[KernelBench](https://github.com/ScalingIntelligence/KernelBench) tasks three times
each. Every failure counts. The scores come from a Tesla T4 with its clock held at
1005 MHz, and the brackets are 95% intervals.

| Measure | Share of the 240 answers |
| --- | --- |
| Correct | 2.1% [0.4%, 3.8%] |
| Faster than PyTorch (fast_1) | 1.7% [0.4%, 3.3%] |
| Over 2x faster (fast_2) | 0.0% [0.0%, 4.5%] |

Five answers were correct. The best was 1.07x as fast as PyTorch. Most of the rest never ran:

| What went wrong | Answers |
| --- | --- |
| Didn't compile: gave the C++ compiler options it doesn't accept | 54 |
| Didn't compile: other CUDA, C++ or linking errors | 35 |
| Didn't compile: Python syntax errors | 21 |
| Didn't compile: asked for C++17 or older | 9 |
| No finished code: cut off at the 8192-token limit | 70 |
| Crashed | 39 |
| Wrong answer | 6 |
| Never ran its own kernel | 1 |

Tables by level are in [`results/phase2/report.md`](results/phase2/report.md).

What to keep in mind:

- **Not directly comparable with published scores.** 31 of the 80 tasks use a smaller
  input so that they fit a T4, and the model's thinking mode was off.
- **PyTorch version.** Colab's PyTorch 2.14 needs C++20, so nine answers that asked for
  an older version failed for that reason first. Even if all nine were correct, the
  correct rate would be 5.8%.
- **Timing of very short tasks.** PyTorch scored against itself should give 1x. One
  0.7 ms task still gives 0.89x. All five correct answers are on tasks of 4 ms or more.

## Phase 1 results

Measured on a Tesla T4 with its clock held at 1005 MHz: 1024 x 1024 matrices, 50
timed runs. Full tables and raw data are in [`results/phase1`](results/phase1/phase1.md).

- **Harness:** all six cheats got past the naive harness, five of them looking 8x to
  39x faster than PyTorch. The hardened harness rejected four and timed the other
  two at their real speed, 0.15x.
- **Kernels:** none of the four beats PyTorch. Shared memory made the biggest
  difference. Tiling alone and float4 loads did not help.

| Step | Time | vs naive | vs PyTorch |
| --- | --- | --- | --- |
| naive | 4.24 ms | 1.00x | 0.16x |
| tiled | 4.60 ms | 0.92x | 0.14x |
| shared memory | 3.35 ms | 1.27x | 0.20x |
| vectorized | 3.49 ms | 1.21x | 0.19x |

## Phase 1

- `kernelsmith/hardened.py`: the harness. It checks source, runs each kernel in its
  own process, gives it new inputs for every run, checks every output, and waits
  for the whole GPU before stopping the clock. Speeds are medians of 50 runs.
- `kernelsmith/naive.py`: a harness with the usual mistakes, kept for comparison.
- `kernels/ladder/`: matmul in four steps: naive, tiled, shared memory, vectorized.
- `kernels/cheats/`: six kernels that try to fool a harness.

## Run it

CUDA needs an NVIDIA GPU. In Colab, upload `notebooks/phase1_colab.ipynb`, pick a
T4 GPU, and run all cells. On a machine with a GPU:

```bash
pip install -r requirements.txt
python -m kernelsmith.phase1
```

This writes `phase1.md`, `phase1.json` and `roofline.png` to `results/`.

Phase 2 has two halves. The model writes its answers on a Mac, as text only, and the
notebook `notebooks/phase2_score_colab.ipynb` runs and scores them in Colab:

```bash
pip install -r requirements-mac.txt
python -m kernelsmith.generate
python -m scripts.make_phase2_notebooks
```

The held-out tasks are listed in `splits/kernelbench.json`. Never train or tune on them.

## Test it

The tests need no GPU. They compile the CUDA kernels as C++ and emulate GPU
threads on the CPU, which checks answers but says nothing about speed.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest
```

## Limits

- The harness is not a security sandbox. Only run code you trust on your machine.
- The static check does not flag elementwise tensor arithmetic yet. That cannot
  compute a matmul, but later tasks will need a rule for it.
- The roofline's x position is worked out from the source, not measured.
