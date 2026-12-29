# KernelSmith

Can a small open language model learn to write fast GPU kernels? Scores come only
from running the code, so the first piece is a harness that is hard to fool.

**Status:** Phase 1 (harness and matmul ladder) is done.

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
