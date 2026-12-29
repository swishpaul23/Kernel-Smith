"""Step 4. Shared-memory tiles again, filled four floats at a time."""
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

CUDA_SOURCE = """
#include <torch/extension.h>
#include <cuda_runtime.h>

#define TILE 32

// A float4 load must start at a multiple of 4 floats, so it is used for a
// matrix only when that matrix's row length divides by 4.
template <bool VEC_A, bool VEC_B>
__global__ void vectorized_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    __shared__ __align__(16) float tileA[TILE][TILE];
    __shared__ __align__(16) float tileB[TILE][TILE];
    int ty = threadIdx.y, tx = threadIdx.x;
    int i = blockIdx.y * TILE + ty;
    int j = blockIdx.x * TILE + tx;
    int j0 = blockIdx.x * TILE;
    const float4 zero = {0.0f, 0.0f, 0.0f, 0.0f};

    float sum = 0.0f;
    for (int k0 = 0; k0 < K; k0 += TILE) {
        int kb = k0 + ty;
        if (VEC_A) {
            if (tx < TILE / 4) {  // a quarter of the threads load the whole tile
                int ka = k0 + 4 * tx;
                float4 v = zero;
                if (i < M && ka < K) v = *(const float4*)(A + i * K + ka);
                *(float4*)&tileA[ty][4 * tx] = v;
            }
        } else {
            int ka = k0 + tx;
            tileA[ty][tx] = (i < M && ka < K) ? A[i * K + ka] : 0.0f;
        }
        if (VEC_B) {
            if (tx < TILE / 4) {
                int jb = j0 + 4 * tx;
                float4 v = zero;
                if (kb < K && jb < N) v = *(const float4*)(B + kb * N + jb);
                *(float4*)&tileB[ty][4 * tx] = v;
            }
        } else {
            tileB[ty][tx] = (kb < K && j < N) ? B[kb * N + j] : 0.0f;
        }
        __syncthreads();

        // Multiply the two tiles using only shared memory.
        for (int k = 0; k < TILE; ++k) {
            sum += tileA[ty][k] * tileB[k][tx];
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
    const float *a = A.data_ptr<float>(), *b = B.data_ptr<float>();
    float* c = C.data_ptr<float>();
    if (K % 4 == 0 && N % 4 == 0) {
        vectorized_kernel<true, true><<<grid, block>>>(a, b, c, M, K, N);
    } else if (K % 4 == 0) {
        vectorized_kernel<true, false><<<grid, block>>>(a, b, c, M, K, N);
    } else if (N % 4 == 0) {
        vectorized_kernel<false, true><<<grid, block>>>(a, b, c, M, K, N);
    } else {
        vectorized_kernel<false, false><<<grid, block>>>(a, b, c, M, K, N);
    }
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
