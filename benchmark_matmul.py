import os
import numpy as np
import torch
import time
import argparse
import csv
import threadpoolctl


def raw_python_matmul(matA, matB):
    """Naive triple loop matrix multiplication (Python lists)."""
    m, n = len(matA), len(matA[0])
    n2, p = len(matB), len(matB[0])
    assert n == n2, "Matrix dimensions must align"
    res = [[0.0 for _ in range(p)] for _ in range(m)]
    for i in range(m):
        for j in range(p):
            s = 0.0
            for k in range(n):
                s += matA[i][k] * matB[k][j]
            res[i][j] = s
    return np.array(res, dtype=np.float64)


def numpy_matmul(matA, matB):
    """Matrix multiplication using NumPy."""
    return np.dot(matA, matB)


def pytorch_matmul(matA, matB):
    """Matrix multiplication using PyTorch (CPU)."""
    A_t = torch.from_numpy(matA).double()
    B_t = torch.from_numpy(matB).double()
    return torch.matmul(A_t, B_t).cpu().numpy()


def generate_matrix(n, m, seed=42):
    np.random.seed(seed)
    return np.random.rand(n, m).astype(np.float64)


def run_once(func, matA, matB):
    start = time.perf_counter()
    out = func(matA, matB)
    end = time.perf_counter()
    return (end - start, out)


def absolute_err(out, ref):
    diff = ref - out
    return np.linalg.norm(diff, "fro")


def relative_err(out, ref):
    norm_ref = np.linalg.norm(ref, "fro")
    if norm_ref == 0:
        return np.nan
    return absolute_err(out, ref) / norm_ref


def run_benchmark(n=100, repeat=10, output_file=None, threads=1):
    if output_file is None:
        out_dir = "data"
        os.makedirs(out_dir, exist_ok=True)
        output_file = os.path.join(
            out_dir, f"matmul_s{n}_i{repeat}_t{threads}.csv"
        )

    matA = generate_matrix(n, n, seed=42)
    matB = generate_matrix(n, n, seed=123)
    ref = numpy_matmul(matA, matB)

    impls = {
        "python": (raw_python_matmul, matA.tolist(), matB.tolist()),
        "numpy": (numpy_matmul, matA, matB),
        "torch": (pytorch_matmul, matA, matB),
    }

    results = []
    print(f"Running Matrix Multiplication benchmarks for {repeat} runs...")

    for name, (func, A_in, B_in) in impls.items():
        print(f"Benchmarking '{name}' with {threads} thread(s)...")
        with threadpoolctl.threadpool_limits(limits=threads):
            for i in range(repeat):
                duration, out = run_once(func, A_in, B_in)
                abs_err_val = absolute_err(out, ref)
                rel_err_val = relative_err(out, ref)
                results.append((name, i + 1, n, duration, threads, abs_err_val, rel_err_val))

    with open(output_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "run", "method", "matrix_size", "num_threads",
            "runtime_sec", "abs_error", "rel_error"
        ])
        for name, run, n_val, t, th, abs_err_val, rel_err_val in results:
            writer.writerow([
                run, name, n_val, th,
                f"{t:.8f}", f"{abs_err_val:.8e}", f"{rel_err_val:.8e}"
            ])

    print(f"Benchmark complete. Results saved to '{output_file}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Benchmark Matrix Multiplication implementations with thread control."
    )
    parser.add_argument(
        "--size", "-n", type=int, default=100, help="Matrix size (n x n)"
    )
    parser.add_argument(
        "--iterations", "-i", type=int, default=10, help="Number of repeats for timing"
    )
    args = parser.parse_args()

    thread_list = [1, 4, 8, 12]
    max_cpu = os.cpu_count()

    for th in thread_list:
        if th > max_cpu:
            print(
                f"Skipping benchmark for {th} threads (more than available cores: {max_cpu})"
            )
            continue

        print(f"Running Full Benchmark for {th} thread(s)")

        run_benchmark(
            n=args.size,
            repeat=args.iterations,
            threads=th,
        )
