"""Step 2. The same reads, but all threads in a block work through K one tile at a time.

This was slower than naive on a T4 (7.4 ms against 6.8 ms). The likely reason is
that the threads already stay close enough together for the caches to work, so
the waiting only adds cost. It is kept as the step that shows why shared memory
is needed."""
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

CUDA_SOURCE = """
#include <torch/extension.h>
#include <cuda_runtime.h>

#define TILE 32

// The block finishes one TILE-long stretch of k before anyone starts the next.
// Neighbouring threads then need the same small tiles of A and B at the same
// time, so the hardware caches can serve most of the repeated reads.
__global__ void tiled_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    int i = blockIdx.y * TILE + threadIdx.y;
    int j = blockIdx.x * TILE + threadIdx.x;
    bool inside = i < M && j < N;

    float sum = 0.0f;
    for (int k0 = 0; k0 < K; k0 += TILE) {
        if (inside) {
            int end = min(k0 + TILE, K);
            for (int k = k0; k < end; ++k) {
                sum += A[i * K + k] * B[k * N + j];
            }
        }
        __syncthreads();
    }
    if (inside) C[i * N + j] = sum;
}

torch::Tensor matmul_tiled(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2 && A.size(1) == B.size(0), "shapes do not match");
    A = A.contiguous();
    B = B.contiguous();
    int M = A.size(0), K = A.size(1), N = B.size(1);
    torch::Tensor C = torch::empty({M, N}, A.options());

    // One block of TILE x TILE threads for each TILE x TILE piece of the output.
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    dim3 block(TILE, TILE);
    tiled_kernel<<<grid, block>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, K, N);
    return C;
}
"""

module = load_inline(
    name="matmul_tiled",
    cpp_sources="torch::Tensor matmul_tiled(torch::Tensor A, torch::Tensor B);",
    cuda_sources=CUDA_SOURCE,
    functions=["matmul_tiled"],
)


class ModelNew(nn.Module):
    def forward(self, A, B):
        return module.matmul_tiled(A, B)
