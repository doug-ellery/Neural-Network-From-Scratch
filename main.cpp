#include <iostream>
#include <vector>
#include <algorithm>
#include <unordered_map>
#include "NeuralNet.h"
#include "DataProcessing.h"
#include <memory>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>

int main() {
    //initialize memory pool
    rmm::mr::cuda_memory_resource cuda_mr;
    rmm::mr::pool_memory_resource pool_mr{cuda_mr, rmm::percent_of_free_device_memory(50), std::nullopt};
    rmm::mr::set_current_device_resource(pool_mr);
    //read file data
    std::vector<float> train_images = get_MNIST_Images("train-images-idx3-ubyte");
    std::vector<float> train_labels = get_MNIST_Labels("train-labels-idx1-ubyte");
    std::vector<float> test_images = get_MNIST_Images("t10k-images.idx3-ubyte");
    std::vector<float> test_labels = get_MNIST_Labels("t10k-labels.idx1-ubyte");

    constexpr int numTestSamples = 10000;
    constexpr int numSamples = 60000;
    constexpr int inputSize = 784;
    constexpr int outputSize = 10;
    constexpr int numHiddenLayers = 2;
    constexpr int nodesPerHiddenLayer = 2048;
    constexpr int numModels = 1;
    std::vector<std::unique_ptr<NeuralNet>> nets;
    for(int i = 0; i < numModels; i++){nets.push_back(std::make_unique<NeuralNet>(
        numHiddenLayers,
        nodesPerHiddenLayer,
        inputSize,
        outputSize,
        numSamples,
        train_images,
        train_labels,
        Activation_funcs::ReLU
    ));}
    std::cout<<"Network stats:\nHidden Layers = "<<numHiddenLayers<<"\nNodes per hidden layer = "<<nodesPerHiddenLayer<<"\n";
    for(auto& curr_net : nets){
        std::cout<<"Train begin\n\n";
        curr_net->train();
    }
    std::vector<std::unordered_map<int,int>> prediction_freqs(numTestSamples);
    for(auto& curr_net : nets){
        std::vector<float> predictions = curr_net->predict(test_images, numTestSamples);
        for(int i = 0; i < numTestSamples; i++){
            auto pred_begin = predictions.begin() + i * outputSize;
            int predicted = std::max_element(pred_begin, pred_begin + outputSize) - pred_begin;
            prediction_freqs[i][predicted]++;
        }
    }
    std::vector<int> actualPreds(numTestSamples, 0);
    for(int i = 0; i < numTestSamples; i++){
        int prediction = std::max_element(prediction_freqs[i].begin(), prediction_freqs[i].end(), 
        [](const auto& a, const auto& b){return a.second < b.second;})->first;
        actualPreds[i] = prediction;
    }
    int correct = 0;
    for(int i = 0; i < numTestSamples; i++){
        auto label_begin = test_labels.begin() + i * outputSize;
        int predicted = actualPreds[i];
        int actual    = std::max_element(label_begin, label_begin + outputSize) - label_begin;
        if(predicted == actual) correct++;
    }
    std::cout << "Test Accuracy: " << 100.0f * correct / numTestSamples << "%\n";
    return 0;
}
