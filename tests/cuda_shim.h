// Runs CUDA-style kernels on the CPU so their arithmetic can be tested on a Mac.
// One OS thread per GPU thread in a block; blocks run one after another.
// It checks answers and indexing only. It says nothing about speed.
#pragma once
#include <algorithm>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__ static
#define __align__(n) __attribute__((aligned(n)))

using std::max;
using std::min;

struct dim3 {
    unsigned x, y, z;
    dim3(unsigned x = 1, unsigned y = 1, unsigned z = 1) : x(x), y(y), z(z) {}
};
struct alignas(16) float4 { float x, y, z, w; };

static thread_local dim3 threadIdx, blockIdx, blockDim, gridDim;

class EmuBarrier {
  public:
    explicit EmuBarrier(int n) : n_(n) {}
    void wait() {
        std::unique_lock<std::mutex> lock(m_);
        long gen = gen_;
        if (++count_ == n_) { count_ = 0; ++gen_; cv_.notify_all(); }
        else cv_.wait(lock, [&] { return gen != gen_; });
    }
  private:
    std::mutex m_;
    std::condition_variable cv_;
    int n_, count_ = 0;
    long gen_ = 0;
};
static EmuBarrier* emu_barrier = nullptr;
inline void __syncthreads() { emu_barrier->wait(); }

inline void emu_launch(dim3 grid, dim3 block, const std::function<void()>& body) {
    int n = block.x * block.y * block.z;
    EmuBarrier barrier(n);
    emu_barrier = &barrier;
    std::vector<std::thread> threads;
    for (int t = 0; t < n; ++t)
        threads.emplace_back([&, t] {
            gridDim = grid; blockDim = block;
            threadIdx = dim3(t % block.x, (t / block.x) % block.y, t / (block.x * block.y));
            for (unsigned z = 0; z < grid.z; ++z)
                for (unsigned y = 0; y < grid.y; ++y)
                    for (unsigned x = 0; x < grid.x; ++x) {
                        blockIdx = dim3(x, y, z);
                        body();
                        barrier.wait();
                    }
        });
    for (auto& t : threads) t.join();
}

typedef void* cudaStream_t;
enum { cudaStreamNonBlocking = 1 };
inline int cudaStreamCreateWithFlags(cudaStream_t* s, unsigned) { *s = s; return 0; }
