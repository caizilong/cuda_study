#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <cuda_runtime.h>

#define THREAD_PER_BLOCK 256

#define CHECK_CUDA(call)                                                   \
    do {                                                                   \
        cudaError_t err = call;                                            \
        if (err != cudaSuccess) {                                          \
            printf("CUDA error at %s:%d: %s\n",                            \
                   __FILE__, __LINE__, cudaGetErrorString(err));           \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

__global__ void reduce(float *input, float *output, int N) {
    __shared__ float shared[THREAD_PER_BLOCK];

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    if (idx < N) {
        shared[tid] = input[idx];
    } else {
        shared[tid] = 0.0f;
    }

    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[blockIdx.x] = shared[0];
    }
}

bool check(float *output, float *result, int n) {
    for (int i = 0; i < n; i++) {
        if (fabs(output[i] - result[i]) > 1e-4) {
            printf("Mismatch at %d: output = %f, result = %f\n", i, output[i], result[i]);
            return false;
        }
    }
    return true;
}

int main() {
    const int N = 32 * 1024 * 1024;

    float *input = (float *)malloc(N * sizeof(float));
    int block_num = (N + THREAD_PER_BLOCK - 1) / THREAD_PER_BLOCK;

    float *output = (float *)malloc(block_num * sizeof(float));
    float *result = (float *)malloc(block_num * sizeof(float));

    float *d_input;
    float *d_output;

    CHECK_CUDA(cudaMalloc((void **)&d_input, N * sizeof(float)));
    CHECK_CUDA(cudaMalloc((void **)&d_output, block_num * sizeof(float)));

    for (int i = 0; i < N; i++) {
        input[i] = 2.0f * (float)drand48() - 1.0f;
    }

    // =========================
    // CPU 计算计时
    // =========================
    auto cpu_start = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < block_num; i++) {
        float cur = 0.0f;
        for (int j = 0; j < THREAD_PER_BLOCK; j++) {
            int idx = i * THREAD_PER_BLOCK + j;
            if (idx < N) {
                cur += input[idx];
            }
        }
        result[i] = cur;
    }

    auto cpu_end = std::chrono::high_resolution_clock::now();

    double cpu_time_ms =
        std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count();

    // =========================
    // GPU 计时事件
    // =========================
    cudaEvent_t gpu_total_start, gpu_total_end;
    cudaEvent_t kernel_start, kernel_end;

    CHECK_CUDA(cudaEventCreate(&gpu_total_start));
    CHECK_CUDA(cudaEventCreate(&gpu_total_end));
    CHECK_CUDA(cudaEventCreate(&kernel_start));
    CHECK_CUDA(cudaEventCreate(&kernel_end));

    dim3 Grid(block_num, 1);
    dim3 Block(THREAD_PER_BLOCK, 1);

    // =========================
    // GPU 总耗时：H2D + kernel + D2H
    // =========================
    CHECK_CUDA(cudaEventRecord(gpu_total_start));

    CHECK_CUDA(cudaMemcpy(d_input, input,
                          N * sizeof(float),
                          cudaMemcpyHostToDevice));

    // =========================
    // GPU kernel 纯计算耗时
    // =========================
    CHECK_CUDA(cudaEventRecord(kernel_start));

    reduce<<<Grid, Block>>>(d_input, d_output, N);

    CHECK_CUDA(cudaEventRecord(kernel_end));

    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaEventSynchronize(kernel_end));

    CHECK_CUDA(cudaMemcpy(output, d_output,
                          block_num * sizeof(float),
                          cudaMemcpyDeviceToHost));

    CHECK_CUDA(cudaEventRecord(gpu_total_end));
    CHECK_CUDA(cudaEventSynchronize(gpu_total_end));

    float gpu_kernel_time_ms = 0.0f;
    float gpu_total_time_ms = 0.0f;

    CHECK_CUDA(cudaEventElapsedTime(&gpu_kernel_time_ms,
                                    kernel_start,
                                    kernel_end));

    CHECK_CUDA(cudaEventElapsedTime(&gpu_total_time_ms,
                                    gpu_total_start,
                                    gpu_total_end));

    if (check(output, result, block_num)) {
        printf("Correct!\n");
    } else {
        printf("Wrong!\n");
    }

    printf("CPU compute time:       %.6f ms\n", cpu_time_ms);
    printf("GPU kernel time:        %.6f ms\n", gpu_kernel_time_ms);
    printf("GPU total time:         %.6f ms\n", gpu_total_time_ms);
    printf("GPU total includes:     Host-to-Device copy + kernel + Device-to-Host copy\n");

    CHECK_CUDA(cudaEventDestroy(gpu_total_start));
    CHECK_CUDA(cudaEventDestroy(gpu_total_end));
    CHECK_CUDA(cudaEventDestroy(kernel_start));
    CHECK_CUDA(cudaEventDestroy(kernel_end));

    CHECK_CUDA(cudaFree(d_input));
    CHECK_CUDA(cudaFree(d_output));

    free(input);
    free(output);
    free(result);

    return 0;
}