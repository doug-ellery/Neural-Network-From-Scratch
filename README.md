# Neural Network From Scratch

A fully connected neural network for MNIST handwritten-digit classification, written from scratch in **C++20 and CUDA**. Training runs entirely on the GPU: the data is copied to the device once, then shuffling, batching, forward and backward passes, and the Adam updates all happen on the GPU with no per-batch host round trips.

The default network (2 hidden layers × 2048 nodes) reaches **~98.5% test accuracy** in about **6.5 seconds** for 30 epochs on an RTX 2070.

## Features

- **Custom CUDA kernels** for bias + activation (ReLU / tanh), numerically stable softmax, cross-entropy cost, backprop deltas, and Adam
- **cuBLAS** SGEMM for every matrix multiply (forward pass, deltas, weight gradients, and bias gradients via a ones-vector GEMM)
- **GPU-side shuffling and batching**: each epoch shuffles an index permutation with Thrust, and gather kernels build each mini-batch directly in the feature-major layout the GEMMs need
- **RMM memory pool** for all device allocations, so there is no `cudaMalloc`/`cudaFree` in the training loop
- **Cost accumulated on the GPU** and read back once per epoch, so there are no per-batch syncs
- **Adam optimizer** with step learning-rate decay (halved every 10 epochs)
- **He / Xavier weight initialization** with cuRAND
- Optional **ensembling** of several independently initialized networks (majority vote)

## Requirements

- Linux with an NVIDIA GPU of the **Turing generation (RTX 20-series) or newer**. CUDA 13 does not support older architectures.
- NVIDIA driver **580 or newer** (the version CUDA 13 requires)
- **CMake 3.24+**
- A conda environment (Miniforge recommended) with the CUDA toolkit, compiler, and RMM

### Creating the conda environment

```bash
conda create -n nn -c rapidsai -c conda-forge \
    librmm=26.10 cuda-version=13.2 cuda-nvcc cuda-cudart-dev \
    libcublas-dev libcurand-dev gxx=14
conda activate nn
```

Thrust, CUB and libcu++ come with the CUDA toolkit and are header-only, so you don't need to install them separately.

## Building

All commands run from the repository root, **with the `nn` environment activated**:

```bash
conda activate nn
cmake -S . -B build -DCMAKE_PREFIX_PATH=$CONDA_PREFIX
cmake --build build -j
```

- `CMAKE_PREFIX_PATH=$CONDA_PREFIX` tells CMake to find RMM and the CUDA libraries in the conda environment.
- The build type defaults to `Release` (`-O3`).
- `CMAKE_CUDA_ARCHITECTURES` is set to `native`, so kernels are compiled for the GPU in the machine you build on.

After the first configure, you only need `cmake --build build` to rebuild. CMake reconfigures automatically when `CMakeLists.txt` changes.

## Running

From the repository root:

```bash
./build/run
```

The MNIST files are opened with relative paths, so run the program from the repository root, not from inside `build/`. All four dataset files are included in the repo:

- `train-images-idx3-ubyte`, `train-labels-idx1-ubyte`: 60,000 training samples
- `t10k-images.idx3-ubyte`, `t10k-labels.idx1-ubyte`: 10,000 test samples

### Example output

```
Network stats:
Hidden Layers = 2
Nodes per hidden layer = 2048
Train begin

Epoch 0 | Avg. Cost Over Mini Batches 0.40761
Epoch 1 | Avg. Cost Over Mini Batches 0.0993534
...
Epoch 29 | Avg. Cost Over Mini Batches 0.000149242
Test Accuracy: 98.42%
```

## Configuration

| Setting | Where | Default |
|---|---|---|
| Hidden layers | `numHiddenLayers` in `main.cpp` | 2 |
| Nodes per hidden layer | `nodesPerHiddenLayer` in `main.cpp` | 2048 |
| Number of ensembled models | `numModels` in `main.cpp` | 1 |
| Activation function | `Activation_funcs::ReLU` / `Tanh` in `main.cpp` | ReLU |
| Batch size | `batch_size` in `NeuralNet.h` | 1024 |
| Epochs | loop bound in `NeuralNet::train()` | 30 |
| Learning rate | `NeuralNet` constructor | 0.001, halved every 10 epochs |

## Benchmarks

A sweep over network sizes on an RTX 2070. Each cell shows test accuracy and the time for training plus prediction, excluding data loading. These are single runs.

| Hidden layers | 64 | 128 | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|---|---|
| 1 | 97.16% / 0.57s | 97.86% / 0.54s | 98.08% / 0.64s | 98.19% / 0.80s | 98.27% / 1.26s | 98.37% / 2.09s | 98.40% / 3.63s |
| 2 | 97.53% / 0.57s | 97.91% / 0.64s | 98.07% / 0.83s | 98.29% / 1.19s | 98.37% / 2.42s | 98.45% / 6.31s | 98.46% / 19.3s |
| 3 | 97.38% / 0.64s | 97.95% / 0.76s | 98.13% / 1.04s | 98.25% / 1.61s | 98.20% / 3.65s | 98.44% / 10.8s | 98.64% / 35.8s |

Small networks are limited by kernel-launch overhead, so time barely changes with width. Above roughly 512 nodes the GEMMs dominate and time grows roughly with width². Accuracy levels off around 98.5%, which is typical for a fully connected network on raw MNIST.

Note: cuBLAS is set to `CUBLAS_TENSOR_OP_MATH`, which lets FP32 GEMMs use FP16 tensor-core math on Turing. This is faster but uses lower input precision.

## Project structure

```
├── main.cpp             # Entry point: memory pool setup, data loading, training, evaluation
├── NeuralNet.h/.cpp     # Network: training loop, forward pass, backprop, prediction
├── Layer.h/.cpp         # One layer's weights, biases, activations, gradients and Adam state
├── CudaInterface.h/.cu  # gpu:: namespace, the C++-facing wrappers around kernels, cuBLAS and Thrust
├── Kernels.h/.cu        # CUDA kernels
├── DataLayouts.h        # MatView (non-owning matrix view), activation enum, Adam parameters
├── DataProcessing.h/.cpp# MNIST file parsing (IDX format), normalization, one-hot labels
├── CudaChecks.h         # cudaCheck / cublasCheck error-checking helpers
├── Stream.h             # Default CUDA stream used for RMM allocations
└── CMakeLists.txt
```

`NeuralNet` and `Layer` are plain C++ and never launch kernels directly. All GPU work goes through the `gpu::` interface in `CudaInterface`.

## Troubleshooting

**`cudaErrorNoDevice: no CUDA-capable device is detected`** (and `nvidia-smi` fails)
The NVIDIA kernel module isn't loaded. This usually happens after a kernel update that didn't install matching NVIDIA modules. Install the modules for the running kernel, for example `sudo apt install linux-modules-nvidia-<version>-open-$(uname -r)`, or reboot into the previous kernel. Then rebuild with `cmake --build build --clean-first` so that `-arch=native` detects the GPU again.

**`fatal error: cuda_runtime.h: No such file or directory`**
The build directory was configured without the conda environment active, so CMake picked up a system compiler or CUDA install. CMake caches its compiler choice, so start fresh:
```bash
conda activate nn
rm -rf build
cmake -S . -B build -DCMAKE_PREFIX_PATH=$CONDA_PREFIX
```

**`nvcc warning : Cannot find valid GPU for '-arch=native'`**
nvcc couldn't see a GPU at build time. Check `nvidia-smi`, then rebuild with `--clean-first`.

**`Failed to open: train-images-idx3-ubyte`**
Run `./build/run` from the repository root, not from inside `build/`.
