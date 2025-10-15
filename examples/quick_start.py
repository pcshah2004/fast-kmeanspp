"""
Quick start example for fast-kmeanspp.

This example shows how to use the library for k-means clustering
with focus on initialization benchmarking.
"""

import numpy as np
from sklearn.datasets import make_blobs
import time

# After building the package, you can import:
# from fast_kmeanspp import KMeans

def example_basic_usage():
    """Basic k-means clustering example."""
    print("=" * 80)
    print("Example 1: Basic Usage")
    print("=" * 80)

    # Generate synthetic data
    X, y_true = make_blobs(n_samples=10000, n_features=50, centers=10, random_state=42)

    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features, 10 true clusters")

    # Import after installation
    from fast_kmeanspp import KMeans

    # Fit k-means
    kmeans = KMeans(n_clusters=10, init='k-means++', random_state=42)
    kmeans.fit(X)

    # Print results
    print(f"\nResults:")
    print(f"  Initialization time: {kmeans.initialization_time_:.4f}s")
    print(f"  Refinement time:     {kmeans.refinement_time_:.4f}s")
    print(f"  Total time:          {kmeans.initialization_time_ + kmeans.refinement_time_:.4f}s")
    print(f"  Lloyd iterations:    {kmeans.n_iter_}")
    print(f"  Final inertia:       {kmeans.inertia_:.2f}")

    # Predict on new data
    X_test, _ = make_blobs(n_samples=100, n_features=50, centers=10, random_state=43)
    labels = kmeans.predict(X_test)
    print(f"\nPredicted {len(labels)} labels for test set")


def example_compare_sklearn():
    """Compare with scikit-learn's k-means."""
    print("\n" + "=" * 80)
    print("Example 2: Comparison with sklearn")
    print("=" * 80)

    from sklearn.cluster import KMeans as SklearnKMeans
    from fast_kmeanspp import KMeans

    # Generate data
    X, _ = make_blobs(n_samples=10000, n_features=50, centers=10, random_state=42)

    # sklearn k-means
    print("\nScikit-learn k-means++:")
    start = time.time()
    sklearn_kmeans = SklearnKMeans(n_clusters=10, init='k-means++', n_init=1, random_state=42)
    sklearn_kmeans.fit(X)
    sklearn_time = time.time() - start
    print(f"  Total time: {sklearn_time:.4f}s")
    print(f"  Inertia: {sklearn_kmeans.inertia_:.2f}")

    # fast-kmeanspp
    print("\nfast-kmeanspp k-means++:")
    start = time.time()
    fast_kmeans = KMeans(n_clusters=10, init='k-means++', random_state=42)
    fast_kmeans.fit(X)
    fast_time = time.time() - start
    print(f"  Init time:  {fast_kmeans.initialization_time_:.4f}s")
    print(f"  Lloyd time: {fast_kmeans.refinement_time_:.4f}s")
    print(f"  Total time: {fast_time:.4f}s")
    print(f"  Inertia: {fast_kmeans.inertia_:.2f}")

    print(f"\nSpeedup: {sklearn_time/fast_time:.2f}x")
    print("\nNote: Inertia values may differ due to different RNG implementations")
    print("(sklearn uses NumPy's RNG, we use C++ std::mt19937_64).")
    print("Both produce valid k-means++ initializations!")


def example_scalability():
    """Test scalability with different dataset sizes."""
    print("\n" + "=" * 80)
    print("Example 3: Scalability Test")
    print("=" * 80)

    from fast_kmeanspp import KMeans

    sizes = [1000, 5000, 10000, 50000]
    k = 10
    d = 50

    print(f"\nTesting initialization time scaling (k={k}, d={d}):\n")
    print(f"{'n':>8}  {'Init Time (s)':>15}  {'Total Time (s)':>15}")
    print("-" * 45)

    for n in sizes:
        X, _ = make_blobs(n_samples=n, n_features=d, centers=k, random_state=42)

        kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
        kmeans.fit(X)

        total_time = kmeans.initialization_time_ + kmeans.refinement_time_
        print(f"{n:>8}  {kmeans.initialization_time_:>15.4f}  {total_time:>15.4f}")


if __name__ == "__main__":
    print("\nfast-kmeanspp Quick Start Examples")
    print("=" * 80)
    print("\nNote: Make sure you have built and installed the package first:")
    print("  pip install -e .")
    print()

    try:
        example_basic_usage()
        example_compare_sklearn()
        example_scalability()

        print("\n" + "=" * 80)
        print("All examples completed successfully!")
        print("=" * 80)

    except ImportError as e:
        print(f"\nError: {e}")
        print("\nPlease build and install the package first:")
        print("  pip install -e .")
