#pragma once

#include "DataLayouts.h"
#include <cublas_v2.h>
#include <cstdint>

//rule of thumb for this interface: any MatF/CMatF is a view for something that lives on the GPU
namespace gpu{
    void matMul(CMatF, CMatF, MatF, cublasHandle_t, cublasOperation_t opA = CUBLAS_OP_N, cublasOperation_t opB = CUBLAS_OP_N, float scalar = 1.0f);
    void initializeWeights(MatF, unsigned long long, Activation_funcs);
    void cost(CMatF, CMatF, MatF);
    void startingDelta(CMatF, CMatF, MatF);
    void reluDelta(CMatF, MatF);
    void finalizeHiddenLayer(MatF, MatF, CMatF, Activation_funcs);
    void finalizeOutputLayer(MatF, MatF, CMatF);
    void updateParams(MatF, CMatF, MatF, MatF, LayerVals);
    void tanhDelta(CMatF, MatF);
    void transpose(CMatF, MatF);
    void fill(MatF, float);
    void iota(MatI);
    void shuffle(MatI, uint32_t);
    void gatherBatch(CMatF, MatF, CMatI);
    void gatherLabels(CMatF, MatF, CMatI);
}
