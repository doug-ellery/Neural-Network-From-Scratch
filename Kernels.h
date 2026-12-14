#pragma once

#include "DataLayouts.h"

__global__ void weightHeInitializeKernel(float*, int, int, unsigned long long);
__global__ void weightXavierInitializeKernel(float*, int, int, unsigned long long);
__global__ void costKernel(const float* __restrict__, const float* __restrict__, float* __restrict__, int, int);
__global__ void startingDeltaKernel(const float* __restrict__, const float* __restrict__, float*, int, int);
__global__ void reluPrimeKernel(const float* __restrict__, float* __restrict__, int, int);
__global__ void updateParameterKernel(float* __restrict__, const float* __restrict__, float* __restrict__, float* __restrict__, int, float, float, float, float, int);
__global__ void tanhPrimeKernel(const float* __restrict__, float* __restrict__, int, int);
__global__ void transposeKernel(const float* __restrict__, float* __restrict__, int, int);
__global__ void finalizeHiddenLayerKernel(float* __restrict__, float* __restrict__, const float* __restrict__, int, int, Activation_funcs);
__global__ void finalizeOutputLayerKernel(float* __restrict__, float* __restrict__, const float* __restrict__, int, int);
__global__ void fillKernel(float*, int, float);
__global__ void iotaKernel(int*, int);
__global__ void gatherBatchKernel(const float*, float*, const int*, int, int);
__global__ void gatherLabelsKernel(const float*, float*, const int*, int, int);