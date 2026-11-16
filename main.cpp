#include <iostream>
#include <vector>
#include <algorithm>
#include <memory>
#include "NeuralNet.h"
#include "DataProcessing.h"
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

    int numTestSamples = 10000;
    int numSamples = 60000;
    int inputSize = 784;
    int outputSize = 10;
    std::vector<int> numHiddenLayersOps = {2};
    std::vector<int> nodesPerHiddenLayerOps = {2048};
    for(int numHiddenLayers : numHiddenLayersOps){
        for(int nodesPerHiddenLayer : nodesPerHiddenLayerOps){
            auto start = std::chrono::steady_clock::now();
            std::cout<<"Network stats:\nHidden Layers = "<<numHiddenLayers<<"\nNodes per hidden layer = "<<nodesPerHiddenLayer<<"\n";
            std::unique_ptr<NeuralNet> net = std::make_unique<NeuralNet>(
                numHiddenLayers,
                nodesPerHiddenLayer,
                inputSize,
                outputSize,
                numSamples,
                train_images,
                train_labels,
                Activation_funcs::ReLU
            );

            net->train();
            std::vector<float> predictions = net->predict(test_images, numTestSamples);
            auto end = std::chrono::steady_clock::now();
            int correct = 0;
            for(int i = 0; i < numTestSamples; i++){
                auto pred_begin = predictions.begin() + i * outputSize;
                auto label_begin = test_labels.begin() + i * outputSize;
                int predicted = std::max_element(pred_begin, pred_begin + outputSize) - pred_begin;
                int actual    = std::max_element(label_begin, label_begin + outputSize) - label_begin;
                if(predicted == actual) correct++;
            }

            std::cout << "Test Accuracy: " << 100.0f * correct / numTestSamples << "%\n";
            std::cout<<"Time for training and prediction: "<<std::chrono::duration<double>(end - start).count()<<"s\n\n\n";
        }
    }

    return 0;
}
