#pragma once

//the non-owning view that I will use for all gpu memory in my cuda interface
template<typename T>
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