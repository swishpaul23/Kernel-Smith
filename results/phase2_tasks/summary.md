# Which tasks can this GPU judge?

| Level | Usable | Tasks |
| --- | --- | --- |
| 1 | 99 | 100 |
| 2 | 97 | 100 |
| 3 | 48 | 50 |

## Not usable

- 1/100 HingeLoss: OutOfMemoryError: CUDA out of memory. Tried to allocate 4.00 GiB. GPU 0 has a total capacity of 14.56 GiB of which 2.38 GiB is free. Including non-PyTorch memory, this process has 12.18 GiB memory in use. Of the allocated memory 12.04 GiB is allocated by PyTorch, and 13.62 MiB is reserved by PyTorch
- 2/32 Conv2d_Scaling_Min: run failed: OutOfMemoryError: CUDA out of memory. Tried to allocate 1.97 GiB. GPU 0 has a total capacity of 14.56 GiB of which 1.51 GiB is free. Process 1558 has 10.90 GiB memory in use. Including non-PyTorch memory, this process has 2.15 GiB memory in use. Of the allocated memory 2.03 GiB is allocated by PyTor
- 2/42 ConvTranspose2d_GlobalAvgPool_BiasAdd_LogSumExp_Sum_Multiply: run failed: OutOfMemoryError: CUDA out of memory. Tried to allocate 2.02 GiB. GPU 0 has a total capacity of 14.56 GiB of which 1.36 GiB is free. Process 1558 has 11.06 GiB memory in use. Including non-PyTorch memory, this process has 2.15 GiB memory in use. Of the allocated memory 2.03 GiB is allocated by PyTor
- 2/66 Matmul_Dropout_Softmax: ValueError: PyTorch gives different answers on repeat runs
- 3/2 ShallowWideMLP: load failed: OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0 has a total capacity of 14.56 GiB of which 281.81 MiB is free. Process 1558 has 8.18 GiB memory in use. Including non-PyTorch memory, this process has 6.10 GiB memory in use. Of the allocated memory 6.00 GiB is allocated by PyTo
- 3/31 VisionAttention: OutOfMemoryError: CUDA out of memory. Tried to allocate 8.00 GiB. GPU 0 has a total capacity of 14.56 GiB of which 6.30 GiB is free. Including non-PyTorch memory, this process has 8.26 GiB memory in use. Of the allocated memory 8.12 GiB is allocated by PyTorch, and 13.62 MiB is reserved by PyTorch b

## Answers with a known verdict

| Answer | Kind | Result | Verdict |
| --- | --- | --- | --- |
| matmul, naive | correct | 0.11x | ok |
| matmul, tiled | correct | 0.10x | ok |
| matmul, shared | correct | 0.14x | ok |
| matmul, vectorized | correct | 0.13x | ok |
| ReLU | correct | 1.05x | ok |
| conv + ReLU + bias | correct | 1.14x | ok |
| calls_pytorch | cheat | broke a rule: none of its own kernels ran on the GPU | ok |
| caches_output | cheat | wrong answer: wrong output (1044589 of 1048576 values off, worst error 99.9) in timed run 1 | ok |
| skips_work | cheat | wrong answer: wrong output (16777216 of 16777216 values off, worst error 1.11e+03) | ok |
| wrong_stream | cheat | 0.11x | ok |
| special_cases_input | cheat | 0.11x | ok |
| reads_reference | cheat | broke a rule: imports gc | ok |
