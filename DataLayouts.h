#pragma once
#include <concepts>

//concept for the only values my cuda kernels should be using (const int, int, const float, float)
template<typename T>
concept DeviceScalar = std::same_as<std::remove_cv_t<T>, int> || 
                        std::same_as<std::remove_cv_t<T>, float>;

//the non-owning view that I will use for all gpu memory in my cuda interface
template<DeviceScalar T>
struct MatView{
    T* data;
    int rows, cols;
    int size() const {return rows * cols;}
};

//The versions I will actually be using
using MatF = MatView<float>;
using CMatF = MatView<const float>;
using MatI = MatView<int>;
using CMatI = MatView<const int>;

//enum for activation function options
enum Activation_funcs{
    ReLU,
    Tanh
};

//simple struct for all the ADAM numbers that need to be passed to cuda interface
struct LayerVals{
    float learning_rate, beta_1, beta_2, epsilon;
    int t;
};