"""
Benchmark initialization algorithms.

This script provides a framework for comparing different k-means++
initialization algorithms across various metrics:
- Initialization time
- Initialization cost
- Final clustering quality after Lloyd iterations
- Scalability (n, d, k)
"""

import numpy as np
import pandas as pd
import time
from typing import Dict, List, Tuple
from pathlib import Path

from fast_kmeanspp import KMeans, available_algorithms


def generate_synthetic_data(
    n_samples: int,
    n_features: int,
    n_clusters: int,
    cluster_std: float = 1.0,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate synthetic clustered data."""
    from sklearn.datasets import make_blobs

    X, y_true = make_blobs(
        n_samples=n_samples,
        n_features=n_features,
        centers=n_clusters,
        cluster_std=cluster_std,
        random_state=random_state,
    )
    return X, y_true


def benchmark_algorithm(
    algorithm: str,
    X: np.ndarray,
    k: int,
    n_runs: int = 5,
    random_state: int = 42,
) -> Dict:
    """
    Benchmark a single algorithm on dataset X.

    Returns dict with timing and quality metrics.
    """
    init_times = []
    init_costs = []
    final_costs = []
    lloyd_times = []
    lloyd_iters = []

    for run in range(n_runs):
        kmeans = KMeans(
            n_clusters=k,
            init=algorithm,
            max_iter=300,
            random_state=random_state + run,
        )

        kmeans.fit(X)

        init_times.append(kmeans.initialization_time_)
        final_costs.append(kmeans.inertia_)
        lloyd_times.append(kmeans.refinement_time_)
        lloyd_iters.append(kmeans.n_iter_)

    return {
        "algorithm": algorithm,
        "n_samples": X.shape[0],
        "n_features": X.shape[1],
        "k": k,
        "init_time_mean": np.mean(init_times),
        "init_time_std": np.std(init_times),
        "init_time_min": np.min(init_times),
        "final_cost_mean": np.mean(final_costs),
        "final_cost_std": np.std(final_costs),
        "lloyd_time_mean": np.mean(lloyd_times),
        "lloyd_iters_mean": np.mean(lloyd_iters),
        "total_time_mean": np.mean(init_times) + np.mean(lloyd_times),
    }


def run_scalability_benchmark(
    algorithms: List[str] = None,
    n_samples_list: List[int] = [1000, 5000, 10000],
    n_features_list: List[int] = [10, 50, 100],
    k_list: List[int] = [5, 10, 20],
    n_runs: int = 5,
    output_dir: str = "results",
) -> pd.DataFrame:
    """
    Run comprehensive scalability benchmarks.

    Tests how algorithms scale with:
    - Number of samples (n)
    - Number of features (d)
    - Number of clusters (k)
    """
    if algorithms is None:
        algorithms = available_algorithms()

    results = []

    print("Running scalability benchmarks...")
    print(f"Algorithms: {algorithms}")
    print(f"n_samples: {n_samples_list}")
    print(f"n_features: {n_features_list}")
    print(f"k: {k_list}")
    print()

    # Vary n_samples (fix d, k)
    print("Varying n_samples...")
    for n in n_samples_list:
        X, _ = generate_synthetic_data(n, 50, 10)
        for alg in algorithms:
            print(f"  {alg}: n={n}")
            result = benchmark_algorithm(alg, X, 10, n_runs)
            results.append(result)

    # Vary n_features (fix n, k)
    print("\nVarying n_features...")
    for d in n_features_list:
        X, _ = generate_synthetic_data(5000, d, 10)
        for alg in algorithms:
            print(f"  {alg}: d={d}")
            result = benchmark_algorithm(alg, X, 10, n_runs)
            results.append(result)

    # Vary k (fix n, d)
    print("\nVarying k...")
    for k in k_list:
        X, _ = generate_synthetic_data(5000, 50, k)
        for alg in algorithms:
            print(f"  {alg}: k={k}")
            result = benchmark_algorithm(alg, X, k, n_runs)
            results.append(result)

    # Convert to DataFrame
    df = pd.DataFrame(results)

    # Save results
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    df.to_csv(output_path / f"benchmark_results_{timestamp}.csv", index=False)

    print(f"\nResults saved to: {output_path / f'benchmark_results_{timestamp}.csv'}")

    return df


def print_summary(df: pd.DataFrame):
    """Print summary of benchmark results."""
    print("\n" + "=" * 80)
    print("BENCHMARK SUMMARY")
    print("=" * 80)

    for alg in df["algorithm"].unique():
        alg_df = df[df["algorithm"] == alg]
        print(f"\n{alg}:")
        print(f"  Mean init time: {alg_df['init_time_mean'].mean():.4f}s")
        print(f"  Mean final cost: {alg_df['final_cost_mean'].mean():.2f}")
        print(f"  Mean total time: {alg_df['total_time_mean'].mean():.4f}s")


if __name__ == "__main__":
    # Quick test benchmark
    print("Running quick benchmark test...\n")

    algorithms = ["k-means++"]  # Add more as they're implemented

    df = run_scalability_benchmark(
        algorithms=algorithms,
        n_samples_list=[1000, 5000],
        n_features_list=[10, 50],
        k_list=[5, 10],
        n_runs=3,
        output_dir="experiments/results",
    )

    print_summary(df)
