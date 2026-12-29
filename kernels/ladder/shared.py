"""Step 3. Copy each tile into fast on-chip shared memory once, then reuse it."""
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

CUDA_SOURCE = """
#include <torch/extension.h>
#include <cuda_runtime.h>

#define TILE 32

// Each value is read from VRAM once per block and then used by TILE threads.
__global__ void shared_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    __shared__ float tileA[TILE][TILE];
    __shared__ float tileB[TILE][TILE];
    int ty = threadIdx.y, tx = threadIdx.x;
    int i = blockIdx.y * TILE + ty;
    int j = blockIdx.x * TILE + tx;

    float sum = 0.0f;
    for (int k0 = 0; k0 < K; k0 += TILE) {
        // Each thread loads one value of each tile. Past the edge, load zero.
        int ka = k0 + tx, kb = k0 + ty;
        tileA[ty][tx] = (i < M && ka < K) ? A[i * K + ka] : 0.0f;
        tileB[ty][tx] = (kb < K && j < N) ? B[kb * N + j] : 0.0f;
        __syncthreads();

        // Multiply the two tiles using only shared memory.
        for (int k = 0; k < TILE; ++k) {
            sum += tileA[ty][k] * tileB[k][tx];
        }
        __syncthreads();
    }
    if (i < M && j < N) C[i * N + j] = sum;
}

torch::Tensor matmul_shared(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2 && A.size(1) == B.size(0), "shapes do not match");
    A = A.contiguous();
    B = B.contiguous();
    int M = A.size(0), K = A.size(1), N = B.size(1);
    torch::Tensor C = torch::empty({M, N}, A.options());

    // One block of TILE x TILE threads for each TILE x TILE piece of the output.
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    dim3 block(TILE, TILE);
    shared_kernel<<<grid, block>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, K, N);
    return C;
}
"""

module = load_inline(
    name="matmul_shared",
    cpp_sources="torch::Tensor matmul_shared(torch::Tensor A, torch::Tensor B);",
    cuda_sources=CUDA_SOURCE,
    functions=["matmul_shared"],
)


class ModelNew(nn.Module):
    def forward(self, A, B):
        return module.matmul_shared(A, B)
