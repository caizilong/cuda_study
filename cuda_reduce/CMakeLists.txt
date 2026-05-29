
add_executable(reduce_global_memory reduce_global_memory.cu)
target_link_libraries(reduce_global_memory PRIVATE CUDA::cudart)

add_executable(reduce_sum reduce_sum.cu)
target_link_libraries(reduce_sum PRIVATE CUDA::cudart)
