#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <iostream>
#include <cstdlib>

//Helper macros for CUDA
#define CUDA_CHECK(call)                                                      \
do {                                                                          \
    cudaError_t err = call;                                                   \
    if (err != cudaSuccess) {                                                 \
        std::cerr << "CUDA ERROR\n"                                           \
                  << "  File: " << __FILE__ << "\n"                           \
                  << "  Line: " << __LINE__ << "\n"                           \
                  << "  Call: " << #call << "\n"                              \
                  << "  Code: " << err << "\n"                                \
                  << "  Message: " << cudaGetErrorString(err) << std::endl;   \
        exit(EXIT_FAILURE);                                                   \
    }                                                                         \
} while(0)

// Helper macro for cuBLAS errors
#define CUBLAS_CHECK(call) \
{ \
    cublasStatus_t err = call; \
    if(err != CUBLAS_STATUS_SUCCESS) { \
        std::cerr << "cuBLAS Error at line " << __LINE__ << std::endl; \
        exit(EXIT_FAILURE); \
    } \
}