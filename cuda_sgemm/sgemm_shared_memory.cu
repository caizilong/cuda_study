#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <cuda_runtime.h>


#define TILE 16
#define STRIDE 2

#define A(i, j) a[(i) * n + (j)]
#define B(i, j) b[(i) * n + (j)]

#define CHECK_CUDA(call)                                                   \
    do {                                                                   \
        cudaError_t err = call;                                            \
        if (err != cudaSuccess) {                                          \
            printf("CUDA error at %s:%d: %s\n",                            \
                   __FILE__, __LINE__, cudaGetErrorString(err));           \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

void random_matrix(int m, int n, float *a) {
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++)
#if 1
            A(i, j) = 2.0f * (float)drand48() - 1.0f;
#else
            A(i, j) = (j - i) % 3;
#endif
}

int compare_matrices(int m, int n, float *a, float *b) {
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            if (fabsf(A(i, j) - B(i, j)) > 1e-4f) {
                printf("difference at %d %d: %f %f\n",
                       i, j, A(i, j), B(i, j));
                return 1;
            }
        }
    }
    return 0;
}

void cpu_sgemm(const float* A_ptr, const float* B_ptr, float* C_ptr, const int M, const int N, const int K) {
    for (int row = 0; row < M; row++) {
        for (int col = 0; col < N; col++) {
            float sum = 0.0f;

            for (int kk = 0; kk < K; kk++) {
                sum += A_ptr[row * K + kk] * B_ptr[kk * N + col];
            }

            C_ptr[row * N + col] = sum;
        }
    }
}

__global__ void cuda_sgemm(const float* A_ptr, const float* B_ptr, float* C_ptr, const int M, const int N, const int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const int col = blockIdx.x * TILE + tx;
    const int row = blockIdx.y * TILE + ty;

    float sum = 0.0f;

    for (int tile = 0; tile < (K + TILE - 1) / TILE; tile++) {
        int A_col = tile * TILE + tx;
        int B_row = tile * TILE + ty;

        if (row < M && A_col < K) {
            As[ty][tx] = A_ptr[row * K + A_col];
        } else {
            As[ty][tx] = 0.0f;
        }

        if (B_row < K && col < N) {
            Bs[ty][tx] = B_ptr[B_row * N + col];
        } else {
            Bs[ty][tx] = 0.0f;
        }

        __syncthreads();

        for (int kk = 0; kk < TILE; kk++) {
            sum += As[ty][kk] * Bs[kk][tx];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C_ptr[row * N + col] = sum;
    }
}

int main() {
    int m = 256;
    int n = 512;
    int k = 1024;

    const size_t mem_size_A = (size_t)m * k * sizeof(float);
    const size_t mem_size_B = (size_t)k * n * sizeof(float);
    const size_t mem_size_C = (size_t)m * n * sizeof(float);

    float *matrix_A_host = (float *)malloc(mem_size_A);
    float *matrix_B_host = (float *)malloc(mem_size_B);
    float *matrix_C_host_gpu_calc = (float *)malloc(mem_size_C);
    float *matrix_C_host_cpu_calc = (float *)malloc(mem_size_C);

    random_matrix(m, k, matrix_A_host);
    random_matrix(k, n, matrix_B_host);
    memset(matrix_C_host_gpu_calc, 0, mem_size_C);
    memset(matrix_C_host_cpu_calc, 0, mem_size_C);

    float *matrix_A_device;
    float *matrix_B_device;
    float *matrix_C_device;

    CHECK_CUDA(cudaMalloc((void **)&matrix_A_device, mem_size_A));
    CHECK_CUDA(cudaMalloc((void **)&matrix_B_device, mem_size_B));
    CHECK_CUDA(cudaMalloc((void **)&matrix_C_device, mem_size_C));

    CHECK_CUDA(cudaMemcpy(matrix_A_device, matrix_A_host, mem_size_A, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(matrix_B_device, matrix_B_host, mem_size_B, cudaMemcpyHostToDevice));

    // CPU 计时
    auto cpu_start = std::chrono::high_resolution_clock::now();

    cpu_sgemm(matrix_A_host, matrix_B_host, matrix_C_host_cpu_calc, m, n, k);

    auto cpu_end = std::chrono::high_resolution_clock::now();

    double cpu_time_ms = std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count();

    printf("CPU SGEMM time: %.3f ms\n", cpu_time_ms);

    dim3 block(TILE, TILE);
    dim3 grid((n + TILE - 1) / TILE, (m + TILE - 1) / TILE);

    cudaEvent_t gpu_start, gpu_stop;
    CHECK_CUDA(cudaEventCreate(&gpu_start));
    CHECK_CUDA(cudaEventCreate(&gpu_stop));

    // GPU kernel 计时
    CHECK_CUDA(cudaEventRecord(gpu_start));

    cuda_sgemm<<<grid, block>>>(
        matrix_A_device,
        matrix_B_device,
        matrix_C_device,
        m,
        n,
        k
    );

    CHECK_CUDA(cudaGetLastError());

    CHECK_CUDA(cudaEventRecord(gpu_stop));
    CHECK_CUDA(cudaEventSynchronize(gpu_stop));

    float gpu_time_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&gpu_time_ms, gpu_start, gpu_stop));

    printf("GPU SGEMM kernel time: %.3f ms\n", gpu_time_ms);

    CHECK_CUDA(cudaMemcpy(matrix_C_host_gpu_calc, matrix_C_device, mem_size_C, cudaMemcpyDeviceToHost));

    int diff = compare_matrices(m, n, matrix_C_host_cpu_calc, matrix_C_host_gpu_calc);

    if (diff == 0) {
        printf("Result check: PASS\n");
    } else {
        printf("Result check: FAIL\n");
    }

    CHECK_CUDA(cudaEventDestroy(gpu_start));
    CHECK_CUDA(cudaEventDestroy(gpu_stop));

    free(matrix_A_host);
    free(matrix_B_host);
    free(matrix_C_host_cpu_calc);
    free(matrix_C_host_gpu_calc);

    CHECK_CUDA(cudaFree(matrix_A_device));
    CHECK_CUDA(cudaFree(matrix_B_device));
    CHECK_CUDA(cudaFree(matrix_C_device));

    return 0;
}