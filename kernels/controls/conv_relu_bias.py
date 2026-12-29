"""Control for KernelBench task 2/1: PyTorch does the convolution, one kernel does the rest."""
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

CUDA_SOURCE = """
#include <torch/extension.h>
#include <cuda_runtime.h>

// y = max(x, 0) + bias, with one bias value per channel.
__global__ void relu_bias_kernel(const float* x, const float* bias, float* y, int64_t n, int channels, int64_t area) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = (x[i] > 0.0f ? x[i] : 0.0f) + bias[(i / area) % channels];
}

torch::Tensor relu_bias(torch::Tensor x, torch::Tensor bias) {
    x = x.contiguous();
    torch::Tensor y = torch::empty_like(x);
    dim3 grid((x.numel() + 255) / 256);
    dim3 block(256);
    relu_bias_kernel<<<grid, block>>>(
        x.data_ptr<float>(), bias.data_ptr<float>(), y.data_ptr<float>(), x.numel(), x.size(1), x.size(2) * x.size(3));
    return y;
}
"""

module = load_inline(
    name="relu_bias",
    cpp_sources="torch::Tensor relu_bias(torch::Tensor x, torch::Tensor bias);",
    cuda_sources=CUDA_SOURCE,
    functions=["relu_bias"],
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return module.relu_bias(self.conv(x), self.bias)
