cmake_minimum_required(VERSION 3.20)

project(cuda_study LANGUAGES CUDA CXX C)

set(CMAKE_CUDA_ARCHITECTURES 89)

find_package(CUDAToolkit REQUIRED)

add_subdirectory(cuda_reduce)
add_subdirectory(cuda_sgemm)
add_subdirectory(kennel_profiling)
add_subdirectory(tensor_core)