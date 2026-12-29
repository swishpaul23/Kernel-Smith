# KernelSmith

Can a small open language model learn to write fast GPU kernels? Scores come only
from running the code, so the first piece is a harness that is hard to fool.

**Status:** Phase 1 (harness and matmul ladder). On a T4, all six cheats fooled the
naive harness and the hardened one caught all six. The ladder ranking is not
settled: it needs a run with the kernels interleaved.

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
