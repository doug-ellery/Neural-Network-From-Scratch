#pragma once

#include "DataLayouts.h"
#include <cublas_v2.h>

//rule of thumb for this interface: any MatF/CMatF is a view for something that lives on the GPU
namespace gpu{
    void matMul(CMatF, CMatF, MatF, cublasHandle_t, cublasOperation_t opA = CUBLAS_OP_N, cublasOperation_t opB = CUBLAS_OP_N);
    void initializeWeights(MatF, unsigned long, Activation_funcs);
    void cost(CMatF preds, CMatF answers, MatF cost);
    void startingDelta(CMatF preds, CMatF answers, MatF delta);
    void reLUDelta(CMatF z, MatF delta);
    void columnSum(CMatF input, MatF output);
    void finalizeHiddenLayer(MatF z, MatF a, CMatF biases, Activation_funcs af);
    void finalizeOutputLayer(MatF z, MatF a, CMatF biases);
    void scalarMul(MatF mat, float scalar);
    void updateParams(MatF params, CMatF grads, MatF momentum, MatF variance, LayerVals vals);
    void tanhDelta(CMatF a, MatF delta);
    void transpose(CMatF in, MatF out);
}
