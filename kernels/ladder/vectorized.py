"""Step 4. Shared-memory tiles again, with tile A read four floats at a time."""
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

CUDA_SOURCE = """
#include <torch/extension.h>
#include <cuda_runtime.h>

#define TILE 32

// Shared memory is split into 32 banks, and each bank serves one address at a
// time. All 32 threads of a warp want the same values of A, so one float4 load
// gives every thread four of them in a single pass. B is still read one float
// at a time: the threads want 32 neighbouring columns, which sit in 32 banks.
// (Storing tile B transposed, to use float4 there too, sent the whole warp to
// the same 4 banks and made the kernel 5x slower on a T4.)
// Loads from VRAM stay as they were: 32 threads reading 32 neighbouring floats
// already merge into one request, so float4 has nothing to save there.
__global__ void vectorized_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    __shared__ __align__(16) float tileA[TILE][TILE];
    __shared__ __align__(16) float tileB[TILE][TILE];
    int ty = threadIdx.y, tx = threadIdx.x;
    int i = blockIdx.y * TILE + ty;
    int j = blockIdx.x * TILE + tx;
    const float4* rowA = (const float4*)tileA[ty];

    float sum = 0.0f;
    for (int k0 = 0; k0 < K; k0 += TILE) {
        // Each thread loads one value of each tile. Past the edge, load zero.
        int ka = k0 + tx, kb = k0 + ty;
        tileA[ty][tx] = (i < M && ka < K) ? A[i * K + ka] : 0.0f;
        tileB[ty][tx] = (kb < K && j < N) ? B[kb * N + j] : 0.0f;
        __syncthreads();

        for (int k = 0; k < TILE; k += 4) {
            float4 a = rowA[k / 4];
            sum += a.x * tileB[k][tx] + a.y * tileB[k + 1][tx]
                 + a.z * tileB[k + 2][tx] + a.w * tileB[k + 3][tx];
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
