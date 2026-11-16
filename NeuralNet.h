#pragma once

#include "Layer.h"
#include <vector>
#include <cublas_v2.h>
#include <random>
#include <rmm/device_uvector.hpp>
#include <rmm/device_scalar.hpp>

class NeuralNet{
    rmm::device_uvector<float> inputs, correctOutputs, startingDelta, transposed_batch, all_ones, batch_outputs;
    rmm::device_uvector<int> sample_indices;
    rmm::device_scalar<float> epoch_cost;
    float learning_rate;
    int numSamples, outputSize, inputSize;
    static constexpr int batch_size = 1024;
    Activation_funcs activation_func;
    cublasHandle_t handle;
    std::mt19937 rng;
    std::vector<Layer> layers;

    public:
        NeuralNet(int, int, int, int, int, const std::vector<float>&, const std::vector<float>&, Activation_funcs);
        void forwardPass();
        void getStartingDelta();
        void getCost();
        void getAllDeltas();
        void backProp(int);
        void train();
        std::vector<float> predict(const std::vector<float>&, int);
        ~NeuralNet();

        //Delete copying operators for this class
        NeuralNet(const NeuralNet&) = delete;
        NeuralNet& operator=(const NeuralNet&) = delete;
};