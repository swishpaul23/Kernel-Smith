# KernelBench

Copied from [ScalingIntelligence/KernelBench](https://github.com/ScalingIntelligence/KernelBench)
at commit `423217d` (MIT, see `LICENSE`): levels 1 to 3, and the files behind its one-shot
CUDA prompt. The task files are unchanged.

`t4_sizes.json` is ours. It lists the tasks whose inputs are too big for a 16 GB T4 and the
one size that `kernelsmith/bench.py` makes smaller for each, in the prompt and in the test.
`scripts/shrink_tasks.py` writes it. Scores on those tasks are not directly comparable with
published ones.
