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
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
#if 1
            A(i, j) = 2.0f * (float)drand48() - 1.0f;
#else
            A(i, j) = (j - i) % 3;
#endif
        }
    }
}

int compare_matrices(int m, int n, float *a, float *b) {
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            float diff = fabsf(A(i, j) - B(i, j));

            if (diff > 1e-3f) {
                printf("difference at %d %d: cpu = %f, gpu = %f, diff = %f\n",
                       i, j, A(i, j), B(i, j), diff);
                return 1;
            }
        }
    }
    return 0;
}

void cpu_sgemm(
    const float* A_ptr,
    const float* B_ptr,
    float* C_ptr,
    const int M,
    const int N,
    const int K
) {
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

template <int TILE_SIZE, int STRIDE_SIZE>
__global__ void cuda_sgemm(
    const float* A_ptr,
    const float* B_ptr,
    float* C_ptr,
    const int M,
    const int N,
    const int K
) {
    constexpr int STEP = TILE_SIZE * STRIDE_SIZE;

    __shared__ float As[STEP][STEP];
    __shared__ float Bs[STEP][STEP];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const int row_base = blockIdx.y * STEP;
    const int col_base = blockIdx.x * STEP;

    const int tid = ty * TILE_SIZE + tx;
    constexpr int NUM_THREADS = TILE_SIZE * TILE_SIZE;

    float sum[STRIDE_SIZE][STRIDE_SIZE];

    #pragma unroll
    for (int i = 0; i < STRIDE_SIZE; i++) {
        #pragma unroll
        for (int j = 0; j < STRIDE_SIZE; j++) {
            sum[i][j] = 0.0f;
        }
    }

    for (int tile = 0; tile < (K + STEP - 1) / STEP; tile++) {
        const int k_base = tile * STEP;

        for (int idx = tid; idx < STEP * STEP; idx += NUM_THREADS) {
            const int local_row = idx / STEP;
            const int local_col = idx % STEP;

            const int a_row = row_base + local_row;
            const int a_col = k_base + local_col;

            if (a_row < M && a_col < K) {
                As[local_row][local_col] = A_ptr[a_row * K + a_col];
            } else {
                As[local_row][local_col] = 0.0f;
            }

            const int b_row = k_base + local_row;
            const int b_col = col_base + local_col;

            if (b_row < K && b_col < N) {
                Bs[local_row][local_col] = B_ptr[b_row * N + b_col];
            } else {
                Bs[local_row][local_col] = 0.0f;
            }
        }

        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < STEP; kk++) {
            #pragma unroll
            for (int i = 0; i < STRIDE_SIZE; i++) {
                float a_val = As[ty + i * TILE_SIZE][kk];

                #pragma unroll
                for (int j = 0; j < STRIDE_SIZE; j++) {
                    float b_val = Bs[kk][tx + j * TILE_SIZE];
                    sum[i][j] += a_val * b_val;
                }
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < STRIDE_SIZE; i++) {
        const int row = row_base + ty + i * TILE_SIZE;

        #pragma unroll
        for (int j = 0; j < STRIDE_SIZE; j++) {
            const int col = col_base + tx + j * TILE_SIZE;

            if (row < M && col < N) {
                C_ptr[row * N + col] = sum[i][j];
            }
        }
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
    CHECK_CUDA(cudaMemset(matrix_C_device, 0, mem_size_C));

    auto cpu_start = std::chrono::high_resolution_clock::now();

    cpu_sgemm(matrix_A_host, matrix_B_host, matrix_C_host_cpu_calc, m, n, k);

    auto cpu_end = std::chrono::high_resolution_clock::now();

    double cpu_time_ms = std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count();

    printf("CPU SGEMM time: %.3f ms\n", cpu_time_ms);

    constexpr int STEP = TILE * STRIDE;

    dim3 block(TILE, TILE);
    dim3 grid((n + STEP - 1) / STEP, (m + STEP - 1) / STEP);

    cudaEvent_t gpu_start, gpu_stop;
    CHECK_CUDA(cudaEventCreate(&gpu_start));
    CHECK_CUDA(cudaEventCreate(&gpu_stop));

    CHECK_CUDA(cudaEventRecord(gpu_start));

    cuda_sgemm<TILE, STRIDE><<<grid, block>>>(matrix_A_device, matrix_B_device, matrix_C_device, m, n, k);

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