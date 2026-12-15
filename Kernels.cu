#include <cuda_runtime.h>
#include "Kernels.h"
#include <curand_kernel.h>
#include "DataLayouts.h"

//GPU function to get the index and jump value for a particular thread 
//to tell it what items it needs to handle
static __device__ void getIndexJump(int& index, int& jump){
    //get a unique index based on thread ID so that each thread handles its own index.
    index = blockIdx.x * blockDim.x + threadIdx.x;

    //total number of threads
    jump = blockDim.x * gridDim.x;
}

//Kernel to help initialize the weights for a layer, using He initialization
__global__ void weightHeInitializeKernel(float* weights, int size, int n_in, unsigned long long seed){
    int index, jump;
    getIndexJump(index, jump);
    for(int i = index; i < size; i += jump){
        //create RNG state
        curandState state;
        curand_init(seed, i, 0, &state);
        //He Normal Scaling, which works by using the property that for a standard
        //gaussian RV, X = N(0,1), if we multiply by a we get a*X = N(0,a^2). For He normal,
        //we want the random variable: N(0,2/n_in), so we can multiply the standard gaussian 
        //by sqrt(2/n_in) to get this. 
        float sigma = sqrtf(2.0f / n_in);
        float rand_num = curand_normal(&state);
        weights[i] = rand_num * sigma;
    }
}

//very similar to the above kernel, but use sqrt(1.0/n_in), not 2.0
__global__ void weightXavierInitializeKernel(float* weights, int size, int n_in, unsigned long long seed){
    int index, jump;
    getIndexJump(index, jump);
    for(int i = index; i < size; i += jump){
        //create RNG state
        curandState state;
        curand_init(seed, i, 0, &state);
        //Xavier Normal Scaling, which works by using the property that for a standard
        //gaussian RV, X = N(0,1), if we multiply by a we get a*X = N(0,a^2). For He normal,
        //we want the random variable: N(0,1.0/n_in), so we can multiply the standard gaussian 
        //by sqrt(1.0/n_in) to get this. 
        float sigma = sqrtf(1.0f / n_in);
        float rand_num = curand_normal(&state);
        weights[i] = rand_num * sigma;
    }
}

//Kernel for calculating the cost function, using cross entropy
__global__ void costKernel(const float* __restrict__ predictions, const float* __restrict__ correctOnes, float* __restrict__ cost, int numSamples, int outputSize){
    int index, jump;
    getIndexJump(index, jump);
    //i = which sample
    for(int i = index; i < numSamples; i += jump){
        //c = which class
        float sum = 0.0f;
        for(int c = 0; c < outputSize; c++){
            // predictions is feature-major (outputSize x numSamples)
            // correctOnes is sample-major (numSamples x outputSize): index i*outputSize + c
            if(correctOnes[i * outputSize + c] != 0.0f){
                sum += -(1.0f)*(correctOnes[i * outputSize + c] * logf(predictions[c * numSamples + i] + 1e-7f));
            }
        }
        atomicAdd(cost, sum/numSamples);
    }
}

//kernel to get my deltas for the ouput layer, because I am doing batching, this array is
// numNodes x numSamples, as opposed to just numNodes
__global__ void startingDeltaKernel(const float* __restrict__ predictions, const float* __restrict__ correctOnes, float* __restrict__ startingDeltas, int batch_size, int output_size){
    int index, jump;
    getIndexJump(index, jump);
    for(int i = index; i < batch_size*output_size; i+= jump){
        // predictions is feature-major: class c = i/batch_size, sample s = i%batch_size
        // correctOnes is sample-major: index s*output_size + c
        int c = i / batch_size;
        int s = i % batch_size;
        startingDeltas[i] = predictions[i] - correctOnes[s * output_size + c];
    }
}

//kernel to apply relu derivative to the matrix produced from calculating W^t * delta^l+1,
//to give us our delta^1
__global__ void reluPrimeKernel(const float* __restrict__ z, float* __restrict__ deltaL, int n_in, int numSamples){
    int index, jump;
    getIndexJump(index, jump);
    for(int i = index; i < n_in*numSamples; i+= jump){
        //if z_i = negative, relu'(z_i) = 0
        if(z[i] < 0){
            deltaL[i] = 0;
        }
    }
}

//for updating either the weights or biases after running back prop
__global__ void updateParameterKernel(float* __restrict__ params, const float* __restrict__ gradient, float* __restrict__ momentum, float* __restrict__ variance, int size, float learning_rate, float beta_1, float beta_2, float epsilon, int t){
    int index, jump;
    getIndexJump(index, jump);
    for(int i = index; i < size; i += jump){
        float g = gradient[i];
        /*
        Start by updating momentum and variance:
        m = β1 * m + (1 - β1) * gradient
        v = β2 * v + (1 - β2) * gradient²
        */
        momentum[i] = beta_1 * momentum[i] + (1 - beta_1) * g;
        variance[i] = beta_2 * variance[i] + (1 - beta_2) * g * g;
        /*
        Now follow this formula:
        m̂ = m / (1 - β1^t)
        v̂ = v / (1 - β2^t)
        */
        float m_hat, v_hat;
        m_hat = momentum[i] / (1 - powf(beta_1, t));
        v_hat = variance[i] / (1 - powf(beta_2, t));
        /*
        Final step:
        w = w - lr * m̂ / (sqrt(v̂) + ε), this was for weights, but same thing if it is biases
        */
        params[i] = params[i] - learning_rate * m_hat / (sqrtf(v_hat) + epsilon);
        
        
    }
}


__global__ void tanhPrimeKernel(const float* __restrict__ a, float* __restrict__ delta_l, int n_in, int samples){
    int index, jump;
    getIndexJump(index, jump);
    for(int i = index; i < n_in*samples; i += jump){
        delta_l[i] *= 1 - a[i]*a[i];
    }
}


// Transpose a rows x cols matrix (row-major) into a cols x rows matrix (row-major)
__global__ void transposeKernel(const float* __restrict__ in, float* __restrict__ out, int rows, int cols){
    int index, jump;
    getIndexJump(index, jump);
    for(int i = index; i < rows*cols; i += jump){
        int r = i / cols;
        int c = i % cols;
        out[c * rows + r] = in[i];
    }
}

__global__ void finalizeHiddenLayerKernel(float* __restrict__ z, float* __restrict__ a, const float* __restrict__ biases, int rows, int cols, Activation_funcs af){
    int index, jump;
    getIndexJump(index, jump);
    for(int i = index; i < rows*cols; i += jump){
        //z = rows x cols, biases = rows x 1 to save memory, so just figure out what 
        //row in z we are in then add that bias
        int row = i / cols;
        z[i] += biases[row];
        //copy z into activation, don't activate z
        a[i] = z[i];
        //activation time
        if(af == Activation_funcs::ReLU){
            if(a[i] < 0.0f){a[i] = 0.0f;}
        }
        else if(af == Activation_funcs::Tanh){
            a[i] = tanhf(a[i]);
        }
    }
}

//bias add + softmax, a and z = rows x cols
//each thread should be handling one column, or sample of the output, thus there are no race 
//conditions between columns
__global__ void finalizeOutputLayerKernel(float* __restrict__ z, float* __restrict__ a, const float* __restrict__ biases, int rows, int cols){
    int index, jump;
    getIndexJump(index, jump);
    for(int col = index; col < cols; col += jump){
        //add biases
        for(int row = 0; row < rows; row++){
            z[row * cols + col] += biases[row];
        }
        //get max value from this sample
        float max_val = z[col];
        for(int row = 1; row < rows; row++){
            max_val = fmaxf(max_val, z[row * cols + col]);
        }
        //now get softmax sum for this column, clipping the max off
        float sum = 0.0f;
        for(int row = 0; row < rows; row++){
            sum += expf(z[row * cols + col] - max_val);
        }
        //copy z to a and apply softmax
        for(int row = 0; row < rows; row++){
            a[row * cols + col] = expf(z[row * cols + col] - max_val) / sum;
        }
    }
}

__global__ void fillKernel(float* mat, int size, float val){
    int index, jump;
    getIndexJump(index, jump);
    for(int i = index; i < size; i += jump){
        mat[i] = val;
    }
}

//fill matrix with 0..N-1 indexes
__global__ void iotaKernel(int* mat, int size){
    int index, jump;
    getIndexJump(index, jump);
    for(int i = index; i < size; i += jump){
        mat[i] = i;
    }
}

//gather batch into feature major order, batch = input_size x batch_size
__global__ void gatherBatchKernel(const float* __restrict__ src, float* __restrict__ batch, const int* __restrict__ indices, int input_size, int batch_size){
    int index, jump;
    getIndexJump(index, jump);
    for(int i = index; i < input_size * batch_size; i += jump){
        //treat this as a 2D index, with the row corresponding to which feature, and the col corresponding to which sample
        int feature = i / batch_size;
        int sample = i % batch_size;
        int src_sample = indices[sample];
        batch[i] = src[src_sample * input_size + feature];
    }
}

//gather batches outputs, but no transpose needed, just keep it in sample major order
__global__ void gatherLabelsKernel(const float* __restrict__ src_outputs, float* __restrict__ batch_outputs, const int* __restrict__ indices, int output_size, int batch_size){
    int index, jump;
    getIndexJump(index, jump);
    for(int i = index; i < output_size * batch_size; i += jump){
        //no transpose, so the row is which output, and the col is the class within the output
        int output_class = i % output_size;
        int output = i / output_size;
        int src_output = indices[output];
        batch_outputs[i] = src_outputs[src_output * output_size + output_class];
    }
}