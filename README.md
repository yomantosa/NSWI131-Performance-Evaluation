# Matrix Multiplication Benchmark

This project benchmarks the performance and accuracy of different matrix multiplication implementations in Python.

## Overview
Matrix multiplication is a fundamental operation in scientific computing and machine learning.  
The goal of this benchmark is to compare the speed and correctness of naive Python code against optimized numerical libraries.

## Implementations Tested
- **Raw Python** – triple nested loop (baseline, unoptimized)  
- **NumPy** – `numpy.dot`, backed by BLAS (CPU, multi-threaded)  
- **PyTorch** – `torch.matmul`, backed by BLAS (CPU, multi-threaded)  

## Usage
To run the benchmark, specify the matrix size:

```bash
python3 benchmark_matmul.py --size 500
