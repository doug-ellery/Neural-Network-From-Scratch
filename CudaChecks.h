#pragma once
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <iostream>
#include <cstdlib>
#include <source_location>

//cuda checker for memsets mostly
inline void cudaCheck(cudaError_t err, std::source_location loc = std::source_location::current()){
    if(err != cudaSuccess){
        std::cerr << "CUDA error: " << cudaGetErrorString(err)
                << " at " << loc.file_name() << ":" << loc.line() << "\n";
        std::exit(EXIT_FAILURE);
    }
}

//cublas checker
inline void cublasCheck(cublasStatus_t status, std::source_location loc = std::source_location::current()){
    if(status != CUBLAS_STATUS_SUCCESS){
        std::cerr << "cuBLAS error: " << cublasGetStatusString(status)
                << " at " << loc.file_name() << ":" << loc.line() << "\n";
        std::exit(EXIT_FAILURE);
    }
}