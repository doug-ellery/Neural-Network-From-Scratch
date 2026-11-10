#pragma once

template<typename T>
struct MatView{
    T* data;
    int rows, cols;
    int size() const {return rows * cols;}
};