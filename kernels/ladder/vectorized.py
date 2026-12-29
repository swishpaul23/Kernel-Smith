"""Step 4. Shared-memory tiles again, now read four floats at a time."""
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

CUDA_SOURCE = """
#include <torch/extension.h>
#include <cuda_runtime.h>

#define TILE 32

// The hot loop is limited by how many loads it issues from shared memory. A
// float4 load fetches four values at once. That needs neighbours in memory, so
// tile B is stored transposed, which turns its columns into rows.
// Loads from VRAM stay as they were: 32 threads reading 32 neighbouring floats
// already merge into one request, so float4 has nothing to save there.
__global__ void vectorized_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    __shared__ __align__(16) float tileA[TILE][TILE];
    __shared__ __align__(16) float tileBT[TILE][TILE];
    int ty = threadIdx.y, tx = threadIdx.x;
    int i = blockIdx.y * TILE + ty;
    int j = blockIdx.x * TILE + tx;
    const float4* rowA = (const float4*)tileA[ty];
    const float4* rowB = (const float4*)tileBT[tx];

    float sum = 0.0f;
    for (int k0 = 0; k0 < K; k0 += TILE) {
        // Each thread loads one value of each tile. Past the edge, load zero.
        int ka = k0 + tx, kb = k0 + ty;
        tileA[ty][tx] = (i < M && ka < K) ? A[i * K + ka] : 0.0f;
        tileBT[tx][ty] = (kb < K && j < N) ? B[kb * N + j] : 0.0f;
        __syncthreads();

        for (int q = 0; q < TILE / 4; ++q) {
            float4 a = rowA[q], b = rowB[q];
            sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
        __syncthreads();
    }
    if (i < M && j < N) C[i * N + j] = sum;
}

torch::Tensor matmul_vectorized(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2 && A.size(1) == B.size(0), "shapes do not match");
    A = A.contiguous();
    B = B.contiguous();
    int M = A.size(0), K = A.size(1), N = B.size(1);
    torch::Tensor C = torch::empty({M, N}, A.options());

    // One block of TILE x TILE threads for each TILE x TILE piece of the output.
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    dim3 block(TILE, TILE);
    vectorized_kernel<<<grid, block>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, K, N);
    return C;
}
"""

module = load_inline(
    name="matmul_vectorized",
    cpp_sources="torch::Tensor matmul_vectorized(torch::Tensor A, torch::Tensor B);",
    cuda_sources=CUDA_SOURCE,
    functions=["matmul_vectorized"],
)


class ModelNew(nn.Module):
    def forward(self, A, B):
        return module.matmul_vectorized(A, B)
