# fast-kmeanspp Project Overview

## What We Built

A complete, production-ready C++ library with Python bindings for benchmarking k-means++ **initialization algorithms**. The focus is on comparing different seeding strategies, not Lloyd's iterations.

## Current Status

✅ **Core Infrastructure Complete** - Ready to add new algorithms!

### Completed Components

**C++ Core Library:**
- ✅ Modern C++17 architecture with Eigen for linear algebra
- ✅ SIMD-optimized distance computations (auto-vectorization via Eigen)
- ✅ OpenMP parallelization support
- ✅ Efficient dataset abstraction
- ✅ Clean BaseSeeding interface for extensibility
- ✅ Simple Lloyd refinement (not the focus)
- ✅ First algorithm: Standard k-means++

**Python Integration:**
- ✅ pybind11 bindings for zero-copy NumPy interop
- ✅ Scikit-learn compatible KMeans class
- ✅ Complete build system (CMake + setup.py)
- ✅ Python 3.10+ support

**Benchmarking:**
- ✅ Comprehensive benchmarking framework
- ✅ Scalability tests (n, d, k)
- ✅ Initialization time measurement
- ✅ Cost/quality metrics
- ✅ CSV export for analysis

**Documentation:**
- ✅ README with installation and usage
- ✅ Quick start examples
- ✅ Architecture documentation
- ✅ All 9 papers downloaded in `papers/` folder

## Project Structure

```
fast-kmeanspp/
├── papers/                          # 9 research papers (all downloaded)
│   ├── 2024_ICML_NearLinear_kmeans.pdf
│   ├── 2023_ICML_LSDS++.pdf
│   ├── 2023_NeurIPS_PRONE.pdf
│   └── ... (6 more papers)
│
├── include/fast_kmeanspp/           # C++ headers
│   ├── core/
│   │   ├── types.hpp                # Type definitions (Matrix, Vector, etc.)
│   │   ├── dataset.hpp              # Dataset wrapper
│   │   ├── distance.hpp             # SIMD-optimized distance functions
│   │   └── random.hpp               # Sampling utilities (D²-sampling)
│   └── algorithms/
│       ├── base_seeding.hpp         # Abstract base class for all algorithms
│       ├── lloyd.hpp                # Simple Lloyd refinement
│       └── kmeans_plus_plus.hpp     # Standard k-means++ (implemented)
│
├── src/                             # C++ implementations
│   ├── core/
│   │   ├── dataset.cpp
│   │   ├── distance.cpp
│   │   └── random.cpp
│   └── algorithms/
│       ├── base_seeding.cpp         # Factory function
│       ├── lloyd.cpp
│       └── kmeans_plus_plus.cpp     # First algorithm
│
├── python/                          # Python bindings
│   ├── CMakeLists.txt               # Python module build config
│   ├── bindings.cpp                 # pybind11 interface
│   └── fast_kmeanspp/
│       ├── __init__.py              # Package exports
│       └── sklearn_wrapper.py       # Scikit-learn compatible API
│
├── experiments/                     # Benchmarking and experiments
│   ├── benchmarks/
│   │   └── benchmark_initialization.py  # Comprehensive benchmark suite
│   └── datasets/                    # (placeholder for real datasets)
│
├── examples/
│   └── quick_start.py               # Usage examples
│
├── CMakeLists.txt                   # Main build configuration
├── setup.py                         # Python package setup
├── pyproject.toml                   # Modern Python packaging
├── LICENSE                          # MIT License
├── README.md                        # User-facing documentation
└── .gitignore                       # Git ignore rules

```

## Architecture Highlights

### Core Design Pattern

**Easy to add new algorithms!** Each algorithm is one class:

```cpp
class YourSeeding : public BaseSeeding {
public:
    SeedingResult initialize(const Dataset& data, int k) override {
        // Your initialization algorithm here
        // Return: centers, cost, time
    }

    std::string name() const override { return "your-algorithm"; }
};
```

### Key Classes

1. **Dataset** - Wraps Eigen matrix, provides efficient access
2. **BaseSeeding** - Abstract interface all algorithms inherit from
3. **SeedingResult** - Contains centers, cost, timing
4. **LloydRefinement** - Simple shared Lloyd's implementation
5. **KMeans (Python)** - Scikit-learn compatible wrapper

### Performance Features

- **Eigen library**: Auto-vectorization with SSE/AVX
- **OpenMP**: Parallel distance computations
- **Zero-copy**: Direct NumPy ↔ Eigen memory sharing
- **Row-major layout**: Cache-friendly memory access

## Next Steps: Adding Algorithms

### Recommended Implementation Order

**Priority 1: Core Algorithms**
1. **k-means||** (2012) - Parallel variant, widely used
2. **Lightweight Coresets** (2018) - Fast preprocessing
3. **Approximate k-means++** (2016 AAAI) - Sublinear time

**Priority 2: Advanced Methods**
4. **LSDS++** (2023) - Recent dual sampling
5. **MCMC Seeding** (2016 NeurIPS) - MCMC-based
6. **Sketching** (2022) - Dimension reduction

**Priority 3: Cutting Edge**
7. **PRONE** (2023) - 1D projection method
8. **Multi-Swap** (2023) - Local search
9. **Near-Linear** (2024) - Latest algorithm

### Implementation Checklist for Each Algorithm

- [ ] Read paper carefully
- [ ] Create `include/fast_kmeanspp/algorithms/algorithm_name.hpp`
- [ ] Inherit from `BaseSeeding`
- [ ] Implement `initialize(data, k)` method
- [ ] Create `src/algorithms/algorithm_name.cpp`
- [ ] Add to CMakeLists.txt `SOURCES`
- [ ] Register in `base_seeding.cpp` factory
- [ ] Add Python binding in `python/bindings.cpp`
- [ ] Update `available_algorithms()` in `sklearn_wrapper.py`
- [ ] Test with benchmark framework
- [ ] Document in README.md

## How to Build and Test

### First Time Setup

```bash
# Install dependencies (macOS)
brew install eigen pybind11

# Or Ubuntu
sudo apt-get install libeigen3-dev pybind11-dev

# Build and install
pip install -e .
```

### Testing

```bash
# Run examples
python examples/quick_start.py

# Run benchmarks
python experiments/benchmarks/benchmark_initialization.py
```

### Development Workflow

```bash
# After modifying C++ code
pip install -e . --force-reinstall

# Test changes
python -c "from fast_kmeanspp import KMeans; print('Success!')"
```

## Papers to Implement

All papers are in `papers/` directory:

1. ✅ **k-means++** (2007) - IMPLEMENTED
2. **k-means||** (2012 VLDB) - `2012_VLDB_Scalable_kmeans++.pdf`
3. **Approximate k-means++** (2016 AAAI) - `2016_AAAI_Approximate_kmeans++.pdf`
4. **MCMC Seeding** (2016 NeurIPS) - `2016_NeurIPS_Fast_kmeans_Seeding.pdf`
5. **Lightweight Coresets** (2018 KDD) - `2018_KDD_Lightweight_Coresets.pdf`
6. **Sketching** (2022 NeurIPS) - `2022_NeurIPS_Randomized_Sketches.pdf`
7. **LSDS++** (2023 ICML) - `2023_ICML_LSDS++.pdf`
8. **PRONE** (2023 NeurIPS) - `2023_NeurIPS_PRONE.pdf`
9. **Multi-Swap** (2023 NeurIPS) - `2023_NeurIPS_MultiSwap_kmeans.pdf`
10. **Near-Linear** (2024 ICML) - `2024_ICML_NearLinear_kmeans.pdf`

## Key Design Decisions

### Why Eigen?
- Header-only, easy integration
- Excellent auto-vectorization (SIMD)
- Mature, battle-tested
- Good NumPy interop via pybind11

### Why Focus on Initialization?
- Initialization is often the bottleneck for large k
- Quality of initialization affects final clustering
- Most interesting algorithmic innovations are in seeding
- Easy to compare: same Lloyd's iterations for all

### Why Row-Major Matrices?
- Cache-friendly for row-wise operations (common in clustering)
- Better for iterating over points
- Good for SIMD vectorization of distance calculations

## Benchmarking Strategy

### Metrics to Measure

**Primary (Initialization):**
- Initialization time
- Initialization cost (sum of squared distances)
- Scalability w.r.t. n, d, k

**Secondary (Full Pipeline):**
- Total time (init + Lloyd)
- Final clustering cost
- Number of Lloyd iterations
- Approximation ratio vs optimal

### Test Datasets

**Synthetic:**
- Gaussian blobs (varying separation)
- Different scales: small (1k), medium (100k), large (1M+)
- Different dimensions: low (10), medium (100), high (1000+)

**Real-world** (to be added):
- MNIST (70k, 784D)
- CIFAR-10 features
- Text embeddings
- Your own datasets

## Dependencies

**Build-time:**
- CMake 3.15+
- C++17 compiler
- Eigen3 3.3+
- pybind11 2.10+

**Runtime (Python):**
- Python 3.10+
- NumPy 1.21+
- scikit-learn 1.0+
- scipy 1.7+

**Optional (benchmarking):**
- pandas
- matplotlib
- seaborn

## Technical Details

### SIMD Optimization

Distance computation uses Eigen's auto-vectorization:
```cpp
// Automatically uses SSE/AVX
Scalar dist = (a - b).squaredNorm();
```

Eigen detects CPU features at compile time with `-march=native`.

### OpenMP Parallelization

Parallel for loops for large datasets:
```cpp
#pragma omp parallel for if(n > 10000)
for (Index i = 0; i < n; ++i) {
    // Compute distances
}
```

### Memory Efficiency

- Zero-copy NumPy/Eigen interop via pybind11
- Row-major layout for cache efficiency
- Minimal allocations in hot loops

## Contributing

This project is ready for contributions! Areas of interest:

1. **Implement more algorithms** (see papers/)
2. **Add real-world datasets** to experiments/
3. **GPU acceleration** (future)
4. **More distance metrics** (Manhattan, cosine, etc.)
5. **Visualization tools** for benchmarks

## References

See individual papers in `papers/` directory for detailed algorithms.

---

**Project Status:** Core infrastructure complete, ready to implement algorithms from papers!

**License:** MIT (completely open source)

**Python Version:** 3.10+ (using latest features)

**C++ Standard:** C++17 (modern, widely supported)
