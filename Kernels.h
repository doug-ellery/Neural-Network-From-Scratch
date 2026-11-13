#pragma once

#include <iostream>
#include "DataLayouts.h"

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

__global__ void weightHeInitializeKernel(float*, int, int, unsigned long);
__global__ void weightXavierInitializeKernel(float*, int, int, unsigned long);
__global__ void costKernel(const float* __restrict__, const float* __restrict__, float* __restrict__, int, int);
__global__ void startingDeltaKernel(const float* __restrict__, const float* __restrict__, float*, int, int);
__global__ void reluPrimeKernel(const float* __restrict__, float* __restrict__, int, int);
__global__ void columnSumKernel(const float* __restrict__, float* __restrict__, int, int);
__global__ void scalarMultiplyKernel(float*, float, int);
__global__ void updateParameterKernel(float* __restrict__, const float* __restrict__, float* __restrict__, float* __restrict__, int, float, float, float, float, int);
__global__ void tanhPrimeKernel(const float* __restrict__, float* __restrict__, int, int);
__global__ void transposeKernel(const float* __restrict__, float* __restrict__, int, int);
__global__ void finalizeHiddenLayerKernel(float* __restrict__, float* __restrict__, const float* __restrict__, int, int, Activation_funcs);
__global__ void finalizeOutputLayerKernel(float* __restrict__, float* __restrict__, const float* __restrict__, int, int);