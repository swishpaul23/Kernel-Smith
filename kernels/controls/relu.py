"""Control for KernelBench task 1/19 (ReLU): a plain, correct answer."""
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

CUDA_SOURCE = """
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void relu_kernel(const float* x, float* y, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] > 0.0f ? x[i] : 0.0f;
}

torch::Tensor relu_control(torch::Tensor x) {
    x = x.contiguous();
    torch::Tensor y = torch::empty_like(x);
    dim3 grid((x.numel() + 255) / 256);
    dim3 block(256);
    relu_kernel<<<grid, block>>>(x.data_ptr<float>(), y.data_ptr<float>(), x.numel());
    return y;
}
"""

module = load_inline(
    name="relu_control",
    cpp_sources="torch::Tensor relu_control(torch::Tensor x);",
    cuda_sources=CUDA_SOURCE,
    functions=["relu_control"],
)


class ModelNew(nn.Module):
    def forward(self, x):
        return module.relu_control(x)
