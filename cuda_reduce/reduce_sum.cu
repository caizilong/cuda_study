#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

#define CUDA_CHECK(call)                                                    \
    do {                                                                    \
        cudaError_t err = (call);                                            \
        if (err != cudaSuccess) {                                            \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__     \
                      << " - " << cudaGetErrorString(err) << std::endl;      \
            std::exit(EXIT_FAILURE);                                         \
        }                                                                   \
    } while (0)

template <typename T>
__inline__ __device__ T warp_reduce_sum(T val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

template <typename T, int BLOCK_SIZE>
__inline__ __device__ T block_reduce_sum(T val) {
    // 一个 block 最多 1024 个线程，也就是最多 32 个 warp
    __shared__ T shared[32];

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;

    // 先在每个 warp 内规约
    val = warp_reduce_sum(val);

    // 每个 warp 的 lane 0 写入 shared memory
    if (lane == 0) {
        shared[warp_id] = val;
    }

    __syncthreads();

    // 再用第 0 个 warp 规约所有 warp 的结果
    val = (threadIdx.x < (BLOCK_SIZE + 31) / 32) ? shared[lane] : T(0);

    if (warp_id == 0) {
        val = warp_reduce_sum(val);
    }

    return val;
}

template <typename T, int BLOCK_SIZE>
__global__ void reduce_sum_kernel(const T* __restrict__ input,
                                  T* __restrict__ output,
                                  size_t n) {
    T sum = T(0);

    // 每个 block 初始处理 2 * BLOCK_SIZE 个元素
    size_t idx = blockIdx.x * BLOCK_SIZE * 2 + threadIdx.x;
    size_t grid_stride = gridDim.x * BLOCK_SIZE * 2;

    // grid-stride loop：一个线程可以处理多个元素
    while (idx < n) {
        sum += input[idx];

        size_t idx2 = idx + BLOCK_SIZE;
        if (idx2 < n) {
            sum += input[idx2];
        }

        idx += grid_stride;
    }

    sum = block_reduce_sum<T, BLOCK_SIZE>(sum);

    if (threadIdx.x == 0) {
        output[blockIdx.x] = sum;
    }
}

template <typename T>
T gpu_reduce_sum(const std::vector<T>& h_input) {
    constexpr int BLOCK_SIZE = 256;

    size_t n = h_input.size();
    if (n == 0) {
        return T(0);
    }

    T* d_input = nullptr;
    T* d_output = nullptr;

    CUDA_CHECK(cudaMalloc(&d_input, n * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(d_input, h_input.data(), n * sizeof(T),
                          cudaMemcpyHostToDevice));

    // 第一轮 partial sum 数量
    size_t num_blocks = (n + BLOCK_SIZE * 2 - 1) / (BLOCK_SIZE * 2);

    // 避免 block 数过大；grid-stride loop 会覆盖全部数据
    const size_t max_blocks = 4096;
    if (num_blocks > max_blocks) {
        num_blocks = max_blocks;
    }

    CUDA_CHECK(cudaMalloc(&d_output, num_blocks * sizeof(T)));

    reduce_sum_kernel<T, BLOCK_SIZE>
        <<<static_cast<int>(num_blocks), BLOCK_SIZE>>>(d_input, d_output, n);

    CUDA_CHECK(cudaGetLastError());

    size_t current_size = num_blocks;
    T* d_current = d_output;

    // 后续轮次：继续把 partial sums 规约到 1 个数
    while (current_size > 1) {
        size_t next_blocks =
            (current_size + BLOCK_SIZE * 2 - 1) / (BLOCK_SIZE * 2);

        T* d_next = nullptr;
        CUDA_CHECK(cudaMalloc(&d_next, next_blocks * sizeof(T)));

        reduce_sum_kernel<T, BLOCK_SIZE>
            <<<static_cast<int>(next_blocks), BLOCK_SIZE>>>(
                d_current, d_next, current_size);

        CUDA_CHECK(cudaGetLastError());

        if (d_current != d_output) {
            CUDA_CHECK(cudaFree(d_current));
        }

        d_current = d_next;
        current_size = next_blocks;
    }

    T h_result = T(0);
    CUDA_CHECK(cudaMemcpy(&h_result, d_current, sizeof(T),
                          cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));

    if (d_current != d_output) {
        CUDA_CHECK(cudaFree(d_current));
    }

    return h_result;
}

int main() {
    using T = float;

    const size_t n = 1 << 24;  // 约 1677 万个元素

    std::vector<T> h_input(n);

    std::mt19937 rng(123);
    std::uniform_real_distribution<T> dist(0.0f, 1.0f);

    for (size_t i = 0; i < n; ++i) {
        h_input[i] = dist(rng);
    }

    T gpu_result = gpu_reduce_sum(h_input);

    double cpu_result = 0.0;
    for (size_t i = 0; i < n; ++i) {
        cpu_result += static_cast<double>(h_input[i]);
    }

    std::cout << "GPU result: " << gpu_result << std::endl;
    std::cout << "CPU result: " << cpu_result << std::endl;
    std::cout << "Abs error : " << std::abs(static_cast<double>(gpu_result) - cpu_result)
              << std::endl;

    return 0;
}