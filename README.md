# IbraML
A for fun project using C++17 to build a Machine Learning library for Python!
## Why? 

Firstly I wanted to make this to help me drill in the mathematical concepts required for my final year ML module at Uni. Secondly I wanted to practice writing efficient C++,
and get a better idea of what is required to make a python library - both relevant for my final year project. (which is not this)
I'll be starting with Linear Algebra and SVMs, and maybe sometime in the next few months begin adding some more models. 

## Current Status
Core Infrastructure** -- In Progress 
Creating the 'engine' 

## Roadmap

### Phase 1 -- Core (In Progress)
- `Tensor<T>` class with shape, strides, element access, arithmetic operators, and static factories
- `Allocator` abstraction (CPU now, CUDA-ready interface)
- Custom exception hierarchy (`ShapeError`, `DeviceError`, `NotFittedError`)
- Device-aware memory management with RAII and move semantics

### Phase 2 -- Linear Algebra
- Matrix multiplication, transpose, dot product, outer product
- Element-wise operations, reduction (sum, norm, clamp)
- Device-dispatched design (CPU path first, GPU path later)

### Phase 3 -- Support Vector Machine
- SVM kernel functions: Linear, RBF, Polynomial
- Binary SVM classifier using the SMO (Sequential Minimal Optimization) algorithm
- Kernel matrix caching, support vector extraction

### Phase 4 -- Python Bindings
- pybind11 wrapper for `Tensor` and `SVM`
- NumPy interop (zero-copy where possible)
- Pythonic API with scikit-learn-style fit/predict interface

### Phase 5 -- CUDA Acceleration
- `CudaAllocator` (cudaMalloc/cudaFree/cudaMemcpy)
- CUDA kernels for linear algebra operations
- CUDA kernels for SVM kernel matrix computation
- Transparent device dispatch -- model code unchanged

### Future
- Additional models (linear regression, logistic regression, decision trees, neural networks)
- Autograd engine
- Multi-class SVM (one-vs-one, one-vs-rest)
- SVM regression (SVR)
- Model serialization (save/load)

## Architecture


