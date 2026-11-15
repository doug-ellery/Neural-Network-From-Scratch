#include <vector>
#include "Layer.h"
#include <iostream>
#include "CudaInterface.h"
#include <ctime>
#include <cuda_runtime.h>
#include <string>
#include <rmm/device_uvector.hpp>
#include <rmm/cuda_stream_view.hpp>
#include "Stream.h"
#include "DataLayouts.h"
#include "CudaChecks.h"

cublasHandle_t Layer::handle;

Layer::Layer(int nodesThisLayer, int nodesNextLayer, int numSamples, bool lastLayer, Activation_funcs activation_func, int index)
:n_out(nodesNextLayer),
n_in(nodesThisLayer),
samples(numSamples),
weights(nodesThisLayer*nodesNextLayer, default_strm),
biases(nodesNextLayer, default_strm),
a(nodesNextLayer*numSamples, default_strm),
z(nodesNextLayer*numSamples, default_strm),
delta(nodesThisLayer*numSamples, default_strm),
weight_gradients(nodesThisLayer*nodesNextLayer, default_strm),
bias_gradients(nodesNextLayer, default_strm),
m_weights(nodesThisLayer*nodesNextLayer, default_strm),
v_weights(nodesThisLayer*nodesNextLayer, default_strm),
m_biases(nodesNextLayer, default_strm),
v_biases(nodesNextLayer, default_strm)
{
    //n_in = how many nodes are in our layer, n_out = how many nodes are in the next layer,
    //ie. how many weights each node needs to have. n_out = how many nodes are in the next layer,
    //and in this design, biases is going to be the biases for the next layer, just how the 
    //weights are the weights that take us to the next layer, thus there are n_out biases for 
    //the next layer as each node has one bias
    //In multiplication, we will treat weights as an n_out x n_in matrix
    this->lastLayer = lastLayer;
    this->activation_func = activation_func;
    beta_1 = 0.9f;
    beta_2 = 0.999f;
    epsilon = 1e-8f;

    
    //zero out this memory (weights aren't zeroed out because they are initialized below)
    CUDA_CHECK(cudaMemset(biases.data(), 0.0, n_out * sizeof(float)));
    CUDA_CHECK(cudaMemset(m_weights.data(), 0.0, n_in*n_out*sizeof(float)));
    CUDA_CHECK(cudaMemset(v_weights.data(), 0.0, n_in*n_out*sizeof(float)));
    CUDA_CHECK(cudaMemset(m_biases.data(), 0.0, n_out*sizeof(float)));
    CUDA_CHECK(cudaMemset(v_biases.data(), 0.0, n_out*sizeof(float)));

    //weights cannot, use He normal initialization because we are using ReLU for now as the activation function
    //time has second-level precision, so use the index passed in to make sure layers constructed in the same second don't have the same seed
    unsigned long seed = (unsigned long)time(NULL) + index;
    gpu::initializeWeights({weights.data(), n_out, n_in}, seed, activation_func);
}


//getNextLayer will use the weights, biases, and activation to get us the next layer and 
//return the values for this layer
//note that prevLayer should be the attribute "a" for the previous layer

const float* Layer::getNextLayer(const float* prevLayer, int batch_size){
    //multiply weights x prevLayer first, store it in preactivation (z)
    gpu::matMul({weights.data(), n_out, n_in}, {prevLayer, n_in, batch_size}, {z.data(), n_out, batch_size}, handle);
    //add biases/activate
    if(!lastLayer){
        //for relu or tanh
        gpu::finalizeHiddenLayer({z.data(), n_out, batch_size}, {a.data(), n_out, batch_size}, {biases.data(), n_out, 1}, activation_func);
    }
    else{
        //last layer means softmax
        gpu::finalizeOutputLayer({z.data(), n_out, batch_size}, {a.data(), n_out, batch_size}, {biases.data(), n_out, 1});
    }
    return a.data();
}

//get the previous delta given the delta of the layer after this one
//using RELU -> second ptr is z_l, using tanh -> second ptr is a_l
const float* Layer::calculateDelta(const float* deltaLPlusOne, const float* z_l_or_a_l, int batch_size){
    //compute weights^T*delta^l+1 first, where M = n_in, K = n_out, N = samples
    gpu::matMul({weights.data(), n_out, n_in}, {deltaLPlusOne, n_out, batch_size}, {delta.data(), n_in, batch_size}, handle, CUBLAS_OP_T, CUBLAS_OP_N);
    if(activation_func == Activation_funcs::ReLU){
        gpu::reluDelta({z_l_or_a_l, n_in, batch_size}, {delta.data(), n_in, batch_size});
    }
    else if(activation_func == Activation_funcs::Tanh){
        gpu::tanhDelta({z_l_or_a_l, n_in, batch_size}, {delta.data(), n_in, batch_size}); 
    }
    else{
        std::cerr<<"Bad activation func"<<std::endl;
        exit(1);
    }
    return delta.data();
}


//gradient functions, important note: I needed to get passed delta_l because technically 
//the delta stored in this layer is actually delta_l-1, when using standard layer conventions
void Layer::getWeightGradients(const float* delta_l, const float* a_l_minus_one, int batch_size){
    //follow formula: dC/dW_l = delta_l * (a_l-1)^T
    //delta_l = n_out x samples, a_l-1 = n_in x samples
    //average out by multiplying by 1/samples
    gpu::matMul({delta_l, n_out, batch_size}, 
        {a_l_minus_one, n_in, batch_size}, 
        {weight_gradients.data(), n_out, n_in}, 
        handle, CUBLAS_OP_N, CUBLAS_OP_T, 1.0f / batch_size);
}

void Layer::getBiasGradients(const float* delta_l, CMatF all_ones){
    //I need to get the row sums of delta_l into bias grad, which I can do by multiplying
    //delta by a ones vector, in addition, we can handle the 1/batch_size multiplier because cuBLAS
    //can do this for us, hence the last argument
    int batch_size = all_ones.rows;
    gpu::matMul({delta_l, n_out, batch_size}, 
        all_ones, 
        {bias_gradients.data(), n_out, 1}, 
        handle, CUBLAS_OP_N, CUBLAS_OP_N, 1.0f / batch_size);
}
//getter for the preactivation, which is needed so the neural network can give z from one 
//layer to another for the delta calculation
const float* Layer:: getZ() const{
    return z.data();
}

const float* Layer::getActivation() const{
    return a.data();
}

const float* Layer::getDelta() const{
    return delta.data();
}

//updating weights after backprop
void Layer::updateWeights(float learning_rate, int t){
   gpu::updateParams({weights.data(), n_out, n_in}, 
   {weight_gradients.data(), n_out, n_in}, 
   {m_weights.data(), n_out, n_in}, 
   {v_weights.data(), n_out, n_in}, 
   {learning_rate, beta_1, beta_2, epsilon, t});
}

//updating biases after backprop
void Layer::updateBiases(float learning_rate, int t){
    gpu::updateParams({biases.data(), n_out, 1}, 
   {bias_gradients.data(), n_out, 1}, 
   {m_biases.data(), n_out, 1}, 
   {v_biases.data(), n_out, 1}, 
   {learning_rate, beta_1, beta_2, epsilon, t});
}




