#include "CudaInterface.h"
#include "DataLayouts.h"
#include "Kernels.h"
#include <iostream>
#include "CudaChecks.h"
#include <cstdint>
#include <thrust/shuffle.h>
#include <thrust/random.h>
#include <thrust/execution_policy.h>
#include <thrust/device_ptr.h>

//function to get threads per block and number of blocks
static void getThreadsBlocks(int& threadsPerBlock, int& numBlocks, int size){
    //if we have 1024 elements or less, we can have enough threads in 1 block to handle 
    //everything
    if(size <= 1024){
        //calculate next multiple of 32 (to keep warps full)
        threadsPerBlock = ((size + 31) / 32) * 32;
        numBlocks = 1;
    }
    //otherwise we can evenly distribute threads among an appropriate number of blocks
    else{
        //I might play around with how I distribute the threads in this case and see what 
        //is most efficient.
        //highest multiple of 32 for each block
        threadsPerBlock = 1024;
        numBlocks = (size + 1023) / 1024;
    }
}

//multiply two matrices A and B, where A = M x K, B = K x N, after any relevant transposes
//added option to have a scalar in front as well
void gpu::matMul(CMatF A, CMatF B, MatF C, cublasHandle_t handle, cublasOperation_t opA, cublasOperation_t opB, float scalar){
    //dimensions, acounting for traasnpose op
    int M = (opA == CUBLAS_OP_N) ? A.rows : A.cols;
    int K = (opA == CUBLAS_OP_N) ? A.cols : A.rows;
    int N = (opB == CUBLAS_OP_N) ? B.cols : B.rows;

    //get leading dimensions for gemm ex
    int lda = (opB == CUBLAS_OP_N) ? N : K;
    int ldb = (opA == CUBLAS_OP_N) ? K : M;

    //scalars which cublas uses in the equation C = alpha*A*B + beta*C
    //we just want C = A*B, so set alpha/beta accordingly
    const float alpha = scalar;
    const float beta = 0.0f;

    //Cublas uses column major indexing, so we will compute B^t * A^t which equals C^t
    //which is the column major version of C, so when we read it back into the program,
    //C^t will become C because C^t is the column major version of C.
    //Because CUBLAS will automatically interpret A and B as A^t and B^t respectivley,
    //we just need to feed two the matrices backwards (B then A), making sure to 
    //also feed the dimensions backwards as well, as opposed to M,N,K
    cublasCheck(cublasSgemm(handle, opB, opA, N, M, K, &alpha, B.data, lda, A.data, ldb, &beta, C.data, N));
}

//initialize weights depending on activation func used
void gpu::initializeWeights(MatF weights, unsigned long long seed, Activation_funcs af){
    //weights = n_out x n_in
    int threadsPerBlock, numBlocks, n_in = weights.cols;
    getThreadsBlocks(threadsPerBlock, numBlocks, weights.size());
    if(af == Activation_funcs::ReLU){
        weightHeInitializeKernel<<<numBlocks, threadsPerBlock>>>(weights.data, weights.size(), n_in, seed);
    }
    else if(af == Activation_funcs::Tanh){
        weightXavierInitializeKernel<<<numBlocks, threadsPerBlock>>>(weights.data, weights.size(), n_in, seed);
    }
    else{
        std::cerr<<"Bad activation func"<<std::endl;
        exit(1);
    }
    cudaCheck(cudaGetLastError());
}

//cost function for after forward pass is ran (note cost is a scalar ie 1 x 1)
void gpu::cost(CMatF preds, CMatF answers, MatF cost){
    int threadsPerBlock, numBlocks, numSamples = preds.cols, outputSize = preds.rows;
    getThreadsBlocks(threadsPerBlock, numBlocks, preds.size());
    costKernel<<<numBlocks, threadsPerBlock>>>(preds.data, answers.data, cost.data, numSamples, outputSize);
    cudaCheck(cudaGetLastError());
}

//getting the first delta matrix that we need for backprop (delta for the output layer)
void gpu::startingDelta(CMatF preds, CMatF answers, MatF delta){
    int threadsPerBlock, numBlocks, numSamples = preds.cols, outputSize = preds.rows;
    getThreadsBlocks(threadsPerBlock, numBlocks, preds.size());
    startingDeltaKernel<<<numBlocks, threadsPerBlock>>>(preds.data, answers.data, delta.data, numSamples, outputSize);
    cudaCheck(cudaGetLastError());
}

//applying the relu derivative rule (1 or 0) to get the delta for a layer
void gpu::reluDelta(CMatF z, MatF delta){
    int threadsPerBlock, numBlocks, n_in = z.rows, numSamples = z.cols;
    getThreadsBlocks(threadsPerBlock, numBlocks, z.size());
    reluPrimeKernel<<<numBlocks, threadsPerBlock>>>(z.data, delta.data, n_in, numSamples);
    cudaCheck(cudaGetLastError());
}

//interface to add the bias and apply the activation function
//by the end z will hold the result of adding the bias, and a will hold the result of adding and activating
void gpu::finalizeHiddenLayer(MatF z, MatF a, CMatF biases, Activation_funcs af){
    int threadsPerBlock, numBlocks, rows = z.rows, cols = z.cols;
    getThreadsBlocks(threadsPerBlock, numBlocks, z.size());
    finalizeHiddenLayerKernel<<<numBlocks, threadsPerBlock>>>(z.data, a.data, biases.data, rows, cols, af);
    cudaCheck(cudaGetLastError());
}

//add bias, then activate with numerically stable softmax
void gpu::finalizeOutputLayer(MatF z, MatF a, CMatF biases){
    int threadsPerBlock, numBlocks, rows = z.rows, cols = z.cols;
    //one thread per column, not per item
    getThreadsBlocks(threadsPerBlock, numBlocks, cols);
    finalizeOutputLayerKernel<<<numBlocks, threadsPerBlock>>>(z.data, a.data, biases.data, rows, cols);
    cudaCheck(cudaGetLastError());
}

//update parameters using ADAM
void gpu::updateParams(MatF params, CMatF grads, MatF momentum, MatF variance, LayerVals vals){
    int threadsPerBlock, numBlocks, size = params.size();
    getThreadsBlocks(threadsPerBlock, numBlocks, size);
    updateParameterKernel<<<numBlocks, threadsPerBlock>>>(params.data, grads.data, momentum.data, variance.data, 
        size, vals.learning_rate, vals.beta_1, vals.beta_2, vals.epsilon, vals.t);
    cudaCheck(cudaGetLastError());
}

//tanh derivative
void gpu::tanhDelta(CMatF a, MatF delta){
    int threadsPerBlock, numBlocks, n_in = a.rows, samples = a.cols;
    getThreadsBlocks(threadsPerBlock, numBlocks, a.size());
    tanhPrimeKernel<<<numBlocks, threadsPerBlock>>>(a.data, delta.data, n_in, samples);
    cudaCheck(cudaGetLastError());
}

void gpu::transpose(CMatF in, MatF out){
    int threadsPerBlock, numBlocks, rows = in.rows, cols = in.cols;
    getThreadsBlocks(threadsPerBlock, numBlocks, in.size());
    transposeKernel<<<numBlocks, threadsPerBlock>>>(in.data, out.data, rows, cols);
    cudaCheck(cudaGetLastError());
}

void gpu::fill(MatF mat, float val){
    int threadsPerBlock, numBlocks;
    getThreadsBlocks(threadsPerBlock, numBlocks, mat.size());
    fillKernel<<<numBlocks, threadsPerBlock>>>(mat.data, mat.size(), val);
    cudaCheck(cudaGetLastError());
}

//fill index array with 0..N-1
void gpu::iota(MatI mat){
    int threadsPerBlock, numBlocks, size = mat.size();
    getThreadsBlocks(threadsPerBlock, numBlocks, size);
    iotaKernel<<<numBlocks, threadsPerBlock>>>(mat.data, size);
    cudaCheck(cudaGetLastError());
}

//shuffle the index array
void gpu::shuffle(MatI mat, uint32_t seed){
    //use thrust::shuffle for this
    thrust::device_ptr<int> first = thrust::device_pointer_cast(mat.data);
    thrust::shuffle(thrust::device, first, first + mat.size(), thrust::default_random_engine(seed));
}

//gather a batch from the whole data set (sample major) into a feature major layout
//batch = input_size x batch_size
void gpu::gatherBatch(CMatF src, MatF batch, CMatI indices){
    int threadsPerBlock, numBlocks, input_size = batch.rows, batch_size = batch.cols;
    getThreadsBlocks(threadsPerBlock, numBlocks, batch.size());
    gatherBatchKernel<<<numBlocks, threadsPerBlock>>>(src.data, batch.data, indices.data, input_size, batch_size);
    cudaCheck(cudaGetLastError());
}

//same thing as above but gathering the corresponding labels, no transpose this time we handle 
// that with how we index for our delta calculation
void gpu::gatherLabels(CMatF src_outputs, MatF batch_outputs, CMatI indices){
    int threadsPerBlock, numBlocks, output_size = batch_outputs.cols, batch_size = batch_outputs.rows;
    getThreadsBlocks(threadsPerBlock, numBlocks, batch_outputs.size());
    gatherLabelsKernel<<<numBlocks, threadsPerBlock>>>(src_outputs.data, batch_outputs.data, indices.data, output_size, batch_size);
    cudaCheck(cudaGetLastError());
}