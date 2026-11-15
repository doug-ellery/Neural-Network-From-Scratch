#include "NeuralNet.h"
#include "Layer.h"
#include <cuda_runtime.h>
#include <iostream>
#include <climits>
#include <cublas_v2.h>
#include <random>
#include <rmm/device_uvector.hpp>
#include <rmm/device_scalar.hpp> 
#include "Stream.h"
#include "CudaInterface.h"
#include "CudaChecks.h"



NeuralNet::NeuralNet(int numHiddenLayers, int nodesPerHiddenLayer, int inputSize, int outputSize, int numSamples, const std::vector<float>& data, const std::vector<float>& outputs, Activation_funcs activation_func)
:inputs(inputSize*numSamples, default_strm),
correctOutputs(outputSize*numSamples, default_strm),
startingDelta(outputSize*batch_size, default_strm),
transposed_batch(inputSize*batch_size, default_strm),
all_ones(batch_size, default_strm),
batch_outputs(outputSize*batch_size, default_strm),
sample_indices(numSamples, default_strm)
{
    this->numSamples = numSamples;
    this->outputSize = outputSize;
    this->inputSize = inputSize;
    this->activation_func = activation_func;
    learning_rate = 0.001f;
    curr_cost = INT_MAX;
    CUBLAS_CHECK(cublasCreate(&handle));

    //Enable tensor cores to be used
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_TENSOR_OP_MATH));
    Layer::handle = handle;
    //fill all_ones with ones
    gpu::fill({all_ones.data(), batch_size, 1}, 1.0f);
    //fill indices
    gpu::iota({sample_indices.data(), numSamples, 1});
    //create input layer weights
    layers.reserve(numHiddenLayers + 1);
    layers.push_back(Layer(inputSize, nodesPerHiddenLayer, numSamples, false, activation_func, 0));
    int i = 0;
    //create hidden layer weights
    while(i < numHiddenLayers - 1){
        layers.push_back(Layer(nodesPerHiddenLayer, nodesPerHiddenLayer, numSamples, false, activation_func, i + 1));
        i++;
    }
    //create weights that take us to output layer
    layers.push_back(Layer(nodesPerHiddenLayer, outputSize, numSamples, true, activation_func, i + 1));
    CUDA_CHECK(cudaMemcpy(inputs.data(), data.data(), inputSize * numSamples * sizeof(float), cudaMemcpyHostToDevice));
    //get outputs onto GPU
    CUDA_CHECK(cudaMemcpy(correctOutputs.data(), outputs.data(), outputSize*numSamples*sizeof(float), cudaMemcpyHostToDevice));
    //random seed for std::shuffle
    std::random_device rd;
    rng = std::mt19937{rd()};

}


void NeuralNet::forwardPass(){
    const float* prev = layers[0].getNextLayer(transposed_batch.data(), batch_size);
    const float* curr = nullptr;
    for(int i = 1; i < layers.size(); i++){
        curr = layers[i].getNextLayer(prev, batch_size);
        prev = curr;
    }
}

//activation for last layer is the predictions
void NeuralNet::getStartingDelta(){
    gpu::startingDelta({layers.back().getActivation(), outputSize, batch_size}, 
    {batch_outputs.data(), batch_size, outputSize}, 
    {startingDelta.data(), outputSize, batch_size});
}


void NeuralNet::getCost(){
    //calculating the cost
    rmm::device_scalar<float> cost(default_strm);
    gpu::cost({layers.back().getActivation(), outputSize, batch_size}, 
    {batch_outputs.data(), batch_size, outputSize}, 
    {cost.data(), 1, 1});
    curr_cost = cost.value(default_strm);
}

void NeuralNet::getAllDeltas(){
    const float* deltaLPlusOne = startingDelta.data();
    const float* temp = nullptr;
    for(int i = layers.size() - 1; i > 0; i--){
        if(activation_func == Activation_funcs::ReLU){
            temp = layers[i].calculateDelta(deltaLPlusOne, layers[i - 1].getZ(), batch_size);
        }
        else if(activation_func == Activation_funcs::Tanh){
            temp = layers[i].calculateDelta(deltaLPlusOne, layers[i - 1].getActivation(), batch_size);
        }
        else{
            std::cerr<<"Bad activation func"<<std::endl;
            exit(1);
        }
        deltaLPlusOne = temp;
    }
}


void NeuralNet::backProp(int t){
    getCost();
    getStartingDelta();
    getAllDeltas();
    const float* delta_l = startingDelta.data();
    const float* a_l_minus_one = layers.size() == 1 ? transposed_batch.data() : layers[layers.size() - 2].getActivation();
    for(int i = layers.size() - 1; i >= 0; i--){
        //calculate gradients
        layers[i].getWeightGradients(delta_l, a_l_minus_one, batch_size);
        layers[i].getBiasGradients(delta_l, {all_ones.data(), batch_size, 1});

        //update based on those gradients
        layers[i].updateWeights(learning_rate, t);
        layers[i].updateBiases(learning_rate, t);
        delta_l = layers[i].getDelta();
        if(i != 0){
            a_l_minus_one = i == 1 ? transposed_batch.data() : layers[i - 2].getActivation();
        }
    }
}

void NeuralNet::train(){
    //Adam needs this t variable that increments once per epoch
    int t = 1;
    int num_batches = numSamples / batch_size;
    for(int epoch = 0; epoch < 30; epoch++){
        //shuffle gpu indices
        gpu::shuffle({sample_indices.data(), numSamples, 1}, rng());
        float epoch_cost = 0.0f;
        for(int batch = 0; batch < num_batches; batch++){
            //get to correct spot in indices
            const int* batch_indices = sample_indices.data() + batch * batch_size;
            //gather the batch based on shuffled indices
            gpu::gatherBatch({inputs.data(), numSamples, inputSize}, 
            {transposed_batch.data(), inputSize, batch_size}, 
            {batch_indices, 1, batch_size});
            //gather corresponding outputs
            gpu::gatherLabels({correctOutputs.data(), numSamples, outputSize}, 
            {batch_outputs.data(), batch_size, outputSize}, 
            {batch_indices, 1, batch_size});
            forwardPass();
            backProp(t);
            epoch_cost += curr_cost;
            t++;
        }
        std::cout<<"Epoch "<<epoch<<" | Avg. Cost Over Mini Batches "<<epoch_cost / num_batches<<"\n";
    }
}

//predict an output by running a forward pass
std::vector<float> NeuralNet::predict(const std::vector<float>& prediction_inputs, int num_predictions){
    rmm::device_uvector<float> raw_input(prediction_inputs.size(), default_strm);
    CUDA_CHECK(cudaMemcpy(raw_input.data(), prediction_inputs.data(), prediction_inputs.size()*sizeof(float), cudaMemcpyHostToDevice));
    // Transpose from sample-major (num_predictions x inputSize) to feature-major (inputSize x num_predictions)
    rmm::device_uvector<float> transposed_pred(inputSize*num_predictions, default_strm);
    gpu::transpose({raw_input.data(), num_predictions, inputSize}, {transposed_pred.data(), inputSize, num_predictions});
    //same logic as forward pass
    const float* prev = layers[0].getNextLayer(transposed_pred.data(), num_predictions);
    const float* curr = nullptr;
    for(int i = 1; i < layers.size(); i++){
        curr = layers[i].getNextLayer(prev, num_predictions);
        prev = curr;
    }
    // Transpose result from feature-major (outputSize x num_predictions) to sample-major (num_predictions x outputSize)
    rmm::device_uvector<float> transposed_out(outputSize*num_predictions, default_strm);
    gpu::transpose({prev, outputSize, num_predictions}, {transposed_out.data(), num_predictions, outputSize});
    std::vector<float> outVec(outputSize*num_predictions);
    CUDA_CHECK(cudaMemcpy(outVec.data(), transposed_out.data(), outputSize*num_predictions*sizeof(float), cudaMemcpyDeviceToHost));
    return outVec;
}

NeuralNet::~NeuralNet(){
    CUBLAS_CHECK(cublasDestroy(handle));
}

