# fast-kmeanspp

High-performance k-means++ initialization algorithms implemented in C++ with Python bindings and scikit-learn compatibility.

## Overview

`fast-kmeanspp` focuses on **fast and efficient initialization** for k-means clustering. The library implements state-of-the-art algorithms from recent research papers, with emphasis on:

- **Performance**: Optimized C++ implementations with SIMD vectorization and OpenMP parallelization
- **Initialization Quality**: Better seeding leads to better final clusters
- **Scalability**: Efficient algorithms designed for large-scale datasets
- **Compatibility**: Drop-in replacement for scikit-learn's KMeans with `init` parameter
- **Extensibility**: Clean architecture for adding new algorithms

## Key Focus: Initialization, Not Lloyd Iterations

This library is specifically designed to benchmark and compare different k-means++ **initialization strategies**. While a simple Lloyd's algorithm implementation is included for completeness, the main focus is on the seeding phase, which is critical for both clustering quality and overall runtime.

## Algorithms

Based on 9 cutting-edge research papers (see `papers/` directory):

### Currently Implemented
- ✅ **k-means++** (Arthur & Vassilvitskii 2007) - Baseline algorithm

### Coming Soon
- **k-means||** (2012 VLDB) - Parallel oversampling variant
- **Lightweight Coresets** (2018 KDD) - Fast coreset construction
- **Approximate k-means++** (2016 AAAI) - Sublinear time initialization
- **MCMC Fast Seeding** (2016 NeurIPS) - MCMC-based D²-sampling
- **LSDS++** (2023 ICML) - Dual sampling approach
- **Randomized Sketches** (2022 NeurIPS) - Sketching-based dimension reduction
- **PRONE** (2023 NeurIPS) - 1D projection method, O(n log n) time
- **Multi-Swap Local Search** (2023 NeurIPS) - Constant-factor approximation
- **Near-Linear Time** (2024 ICML) - Latest near-linear algorithm with outlier handling

## Installation

### Prerequisites
- Python 3.10+
- C++17 compatible compiler (GCC 7+, Clang 5+, MSVC 2017+)
- CMake 3.15+
- Eigen3 3.3+
- pybind11 2.10+

### From source
```bash
# Clone the repository
git clone https://github.com/yourusername/fast-kmeanspp.git
cd fast-kmeanspp

# Install dependencies (macOS)
brew install eigen pybind11

# Install dependencies (Ubuntu)
sudo apt-get install libeigen3-dev pybind11-dev

# Install package
pip install -e .
```

## Quick Start

```python
from fast_kmeanspp import KMeans
import numpy as np

# Generate sample data
X = np.random.randn(10000, 50)

# Fit k-means with k-means++ initialization
kmeans = KMeans(n_clusters=10, init='k-means++', random_state=42)
kmeans.fit(X)

# Access results
print(f"Initialization time: {kmeans.initialization_time_:.4f}s")
print(f"Lloyd iterations: {kmeans.n_iter_}")
print(f"Final cost: {kmeans.inertia_:.2f}")

# Predict on new data
labels = kmeans.predict(X)
```

## Benchmarking

The library includes a comprehensive benchmarking framework:

```python
from experiments.benchmarks.benchmark_initialization import run_scalability_benchmark

# Run benchmarks comparing all algorithms
results = run_scalability_benchmark(
    algorithms=['k-means++'],  # Add more as implemented
    n_samples_list=[1000, 5000, 10000],
    n_features_list=[10, 50, 100],
    k_list=[5, 10, 20],
    n_runs=5
)
```

Benchmarks measure:
- **Initialization time** - How fast is the seeding?
- **Initialization cost** - Quality of initial centers
- **Final clustering cost** - After Lloyd's iterations
- **Scalability** - Performance vs n (samples), d (dimensions), k (clusters)

## Architecture

The library is designed for easy extensibility:

```
Core Components:
├── Dataset       - Efficient data storage
├── Distance      - SIMD-optimized distance computations
├── BaseSeeding   - Abstract interface for all algorithms
├── Lloyd         - Simple shared refinement (not the focus)
└── Algorithms    - Each paper = one class inheriting BaseSeeding
```

### Adding a New Algorithm

1. Create header in `include/fast_kmeanspp/algorithms/your_algorithm.hpp`
2. Inherit from `BaseSeeding`
3. Implement `initialize(data, k)` method
4. Add implementation in `src/algorithms/your_algorithm.cpp`
5. Register in `base_seeding.cpp` factory
6. Expose in Python bindings

Example:
```cpp
class YourSeeding : public BaseSeeding {
public:
    SeedingResult initialize(const Dataset& data, int k) override {
        // Your algorithm here
    }

    std::string name() const override {
        return "your-algorithm";
    }
};
```

## Performance Tips

- Use OpenMP for parallelization: build with `-DUSE_OPENMP=ON`
- Compile with optimizations: `-DCMAKE_BUILD_TYPE=Release`
- Use native CPU features: `-march=native`
- For very large datasets, consider algorithms with coreset preprocessing

## Development Status

🚧 **Currently in active development**

The core infrastructure is complete with:
- ✅ C++ core library with SIMD-optimized operations
- ✅ Python bindings via pybind11
- ✅ Scikit-learn compatible wrapper
- ✅ First algorithm: k-means++
- ✅ Benchmarking framework
- 🚧 Additional algorithms (in progress)

## Contributing

Contributions welcome! This is an open-source project under the MIT license. Areas of interest:
- Implementing additional algorithms from the papers
- Performance optimizations
- Additional benchmarks and datasets
- Documentation improvements

## License

MIT License - see [LICENSE](LICENSE) file for details.

## References

See `papers/` directory for the 9 research papers implemented in this library. Key references:

1. Arthur, D., & Vassilvitskii, S. (2007). k-means++: The advantages of careful seeding.
2. Bahmani, B., et al. (2012). Scalable k-means++. VLDB.
3. Bachem, O., et al. (2018). Scalable k-Means Clustering via Lightweight Coresets. KDD.

...and 6 more cutting-edge papers (2016-2024).

## Citation

If you use this library in your research, please cite the relevant papers from the `papers/` directory.
