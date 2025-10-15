"""
Benchmark initialization algorithms.

This script provides a framework for comparing different k-means++
initialization algorithms across various metrics:
- Initialization time
- Initialization cost
- Final clustering quality after Lloyd iterations
- Scalability (n, d, k)

All benchmarks run multiple times with different random seeds and report
mean ± std to account for randomness in the algorithms.
"""

import numpy as np
import pandas as pd
import time
from typing import Dict, List, Tuple, Optional
from pathlib import Path

from fast_kmeanspp import KMeans, available_algorithms
from sklearn.cluster import KMeans as SklearnKMeans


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
    implementation: str = "fast_kmeanspp",
) -> Dict:
    """
    Benchmark a single algorithm on dataset X with multiple runs.

    Parameters
    ----------
    algorithm : str
        Algorithm name (e.g., 'k-means++')
    X : np.ndarray
        Dataset (n_samples, n_features)
    k : int
        Number of clusters
    n_runs : int
        Number of runs with different random seeds
    random_state : int
        Base random seed
    implementation : str
        'fast_kmeanspp' or 'sklearn'

    Returns
    -------
    dict
        Benchmark results with mean ± std for all metrics
    """
    init_times = []
    final_costs = []
    lloyd_times = []
    lloyd_iters = []
    total_times = []

    for run in range(n_runs):
        seed = random_state + run

        if implementation == "sklearn":
            start = time.time()
            kmeans = SklearnKMeans(
                n_clusters=k,
                init='k-means++',
                n_init=1,
                max_iter=300,
                random_state=seed,
            )
            kmeans.fit(X)
            total_time = time.time() - start

            # sklearn doesn't separate init/lloyd times, so we estimate
            init_times.append(total_time * 0.1)  # Rough estimate
            lloyd_times.append(total_time * 0.9)
            final_costs.append(kmeans.inertia_)
            lloyd_iters.append(kmeans.n_iter_)
            total_times.append(total_time)

        else:  # fast_kmeanspp
            kmeans = KMeans(
                n_clusters=k,
                init=algorithm,
                max_iter=300,
                random_state=seed,
            )
            kmeans.fit(X)

            init_times.append(kmeans.initialization_time_)
            lloyd_times.append(kmeans.refinement_time_)
            final_costs.append(kmeans.inertia_)
            lloyd_iters.append(kmeans.n_iter_)
            total_times.append(kmeans.initialization_time_ + kmeans.refinement_time_)

    return {
        "algorithm": algorithm,
        "implementation": implementation,
        "n_samples": X.shape[0],
        "n_features": X.shape[1],
        "k": k,
        "n_runs": n_runs,
        # Initialization time
        "init_time_mean": np.mean(init_times),
        "init_time_std": np.std(init_times),
        "init_time_min": np.min(init_times),
        "init_time_max": np.max(init_times),
        # Final cost (inertia)
        "final_cost_mean": np.mean(final_costs),
        "final_cost_std": np.std(final_costs),
        "final_cost_min": np.min(final_costs),
        "final_cost_max": np.max(final_costs),
        # Lloyd iterations
        "lloyd_time_mean": np.mean(lloyd_times),
        "lloyd_time_std": np.std(lloyd_times),
        "lloyd_iters_mean": np.mean(lloyd_iters),
        "lloyd_iters_std": np.std(lloyd_iters),
        # Total time
        "total_time_mean": np.mean(total_times),
        "total_time_std": np.std(total_times),
        "total_time_min": np.min(total_times),
    }


def run_scalability_benchmark(
    algorithms: List[str] = None,
    n_samples_list: List[int] = [1000, 5000, 10000],
    n_features_list: List[int] = [10, 50, 100],
    k_list: List[int] = [5, 10, 20],
    n_runs: int = 5,
    include_sklearn: bool = True,
    output_dir: str = "results",
) -> pd.DataFrame:
    """
    Run comprehensive scalability benchmarks.

    Tests how algorithms scale with:
    - Number of samples (n)
    - Number of features (d)
    - Number of clusters (k)

    Each benchmark runs n_runs times with different random seeds
    and reports mean ± std.

    Parameters
    ----------
    algorithms : List[str], optional
        List of algorithm names. If None, uses all available.
    n_samples_list : List[int]
        List of sample sizes to test
    n_features_list : List[int]
        List of feature dimensions to test
    k_list : List[int]
        List of cluster counts to test
    n_runs : int
        Number of runs per configuration
    include_sklearn : bool
        Whether to include sklearn comparison
    output_dir : str
        Directory to save results

    Returns
    -------
    pd.DataFrame
        Benchmark results
    """
    if algorithms is None:
        algorithms = available_algorithms()

    results = []

    print("Running scalability benchmarks...")
    print(f"Algorithms: {algorithms}")
    print(f"Runs per config: {n_runs}")
    print(f"Include sklearn baseline: {include_sklearn}")
    print(f"n_samples: {n_samples_list}")
    print(f"n_features: {n_features_list}")
    print(f"k: {k_list}")
    print()

    # Vary n_samples (fix d, k)
    print("Varying n_samples (d=50, k=10)...")
    for n in n_samples_list:
        X, _ = generate_synthetic_data(n, 50, 10)

        # Benchmark sklearn baseline
        if include_sklearn:
            print(f"  sklearn: n={n}")
            result = benchmark_algorithm("k-means++", X, 10, n_runs, implementation="sklearn")
            results.append(result)

        # Benchmark our algorithms
        for alg in algorithms:
            print(f"  {alg}: n={n}")
            result = benchmark_algorithm(alg, X, 10, n_runs, implementation="fast_kmeanspp")
            results.append(result)

    # Vary n_features (fix n, k)
    print("\nVarying n_features (n=5000, k=10)...")
    for d in n_features_list:
        X, _ = generate_synthetic_data(5000, d, 10)

        if include_sklearn:
            print(f"  sklearn: d={d}")
            result = benchmark_algorithm("k-means++", X, 10, n_runs, implementation="sklearn")
            results.append(result)

        for alg in algorithms:
            print(f"  {alg}: d={d}")
            result = benchmark_algorithm(alg, X, 10, n_runs, implementation="fast_kmeanspp")
            results.append(result)

    # Vary k (fix n, d)
    print("\nVarying k (n=5000, d=50)...")
    for k in k_list:
        X, _ = generate_synthetic_data(5000, 50, k)

        if include_sklearn:
            print(f"  sklearn: k={k}")
            result = benchmark_algorithm("k-means++", X, k, n_runs, implementation="sklearn")
            results.append(result)

        for alg in algorithms:
            print(f"  {alg}: k={k}")
            result = benchmark_algorithm(alg, X, k, n_runs, implementation="fast_kmeanspp")
            results.append(result)

    # Convert to DataFrame
    df = pd.DataFrame(results)

    # Save results
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"benchmark_results_{timestamp}.csv"
    df.to_csv(output_path / filename, index=False)

    print(f"\nResults saved to: {output_path / filename}")

    return df


def print_summary(df: pd.DataFrame):
    """Print summary of benchmark results with comparison to sklearn."""
    print("\n" + "=" * 80)
    print("BENCHMARK SUMMARY")
    print("=" * 80)
    print("\nNote: All values are mean ± std over multiple runs with different random seeds")
    print("=" * 80)

    # Group by implementation
    for impl in df["implementation"].unique():
        impl_df = df[df["implementation"] == impl]

        for alg in impl_df["algorithm"].unique():
            alg_df = impl_df[impl_df["algorithm"] == alg]

            name = f"{alg} ({impl})"
            print(f"\n{name}:")
            print(f"  Init time:   {alg_df['init_time_mean'].mean():.4f} ± {alg_df['init_time_std'].mean():.4f}s")
            print(f"  Lloyd time:  {alg_df['lloyd_time_mean'].mean():.4f} ± {alg_df['lloyd_time_std'].mean():.4f}s")
            print(f"  Total time:  {alg_df['total_time_mean'].mean():.4f} ± {alg_df['total_time_std'].mean():.4f}s")
            print(f"  Final cost:  {alg_df['final_cost_mean'].mean():.2f} ± {alg_df['final_cost_std'].mean():.2f}")
            print(f"  Lloyd iters: {alg_df['lloyd_iters_mean'].mean():.1f} ± {alg_df['lloyd_iters_std'].mean():.1f}")

    # Compute speedup if both implementations exist
    if len(df["implementation"].unique()) > 1:
        print("\n" + "=" * 80)
        print("SPEEDUP vs sklearn")
        print("=" * 80)

        sklearn_df = df[df["implementation"] == "sklearn"]
        fast_df = df[df["implementation"] == "fast_kmeanspp"]

        if len(sklearn_df) > 0 and len(fast_df) > 0:
            sklearn_time = sklearn_df["total_time_mean"].mean()
            fast_time = fast_df["total_time_mean"].mean()
            speedup = sklearn_time / fast_time

            print(f"\nOverall speedup: {speedup:.2f}x")
            print(f"  sklearn avg total time: {sklearn_time:.4f}s")
            print(f"  fast-kmeanspp avg total time: {fast_time:.4f}s")


if __name__ == "__main__":
    # Quick test benchmark
    print("Fast k-means++ Initialization Benchmark")
    print("=" * 80)
    print("This benchmark runs multiple trials with different random seeds")
    print("and reports mean ± std to account for algorithm randomness.\n")

    algorithms = ["k-means++"]  # Add more as they're implemented

    df = run_scalability_benchmark(
        algorithms=algorithms,
        n_samples_list=[1000, 5000, 10000],
        n_features_list=[10, 50],
        k_list=[5, 10],
        n_runs=5,  # More runs for better statistics
        include_sklearn=True,  # Compare with sklearn
        output_dir="experiments/results",
    )

    print_summary(df)

    print("\n" + "=" * 80)
    print("Benchmark complete!")
    print("=" * 80)
