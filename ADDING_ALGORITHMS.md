# Guide: Adding New k-means++ Initialization Algorithms

This guide walks through adding a new initialization algorithm to fast-kmeanspp.

## Overview

The library is designed so that each paper's algorithm is **one class** that inherits from `BaseSeeding`. You only need to implement the `initialize()` method - everything else is handled by the framework.

## Step-by-Step Process

### 1. Read the Paper

Before coding, understand:
- The algorithm's main idea
- Time complexity: O(?)
- Space complexity: O(?)
- Key hyperparameters (if any)
- Approximation guarantees

### 2. Create Header File

**Location:** `include/fast_kmeanspp/algorithms/your_algorithm.hpp`

**Template:**
```cpp
#pragma once

#include "fast_kmeanspp/algorithms/base_seeding.hpp"

namespace fast_kmeanspp {

/**
 * [Algorithm Name] - [Paper Title]
 *
 * [Brief description of algorithm]
 *
 * Reference: [Authors] ([Year]). [Title]. [Venue].
 *
 * Time complexity: O(...)
 * Space complexity: O(...)
 * Approximation: [guarantee]
 */
class YourAlgorithmSeeding : public BaseSeeding {
public:
    // Constructor with hyperparameters (if needed)
    explicit YourAlgorithmSeeding(
        unsigned int random_state = 0,
        // Add algorithm-specific parameters here
        double param1 = default_value
    ) : BaseSeeding(random_state), param1_(param1) {}

    // Main method - implement your algorithm here
    SeedingResult initialize(const Dataset& data, int k) override;

    // Algorithm metadata
    std::string name() const override {
        return "your-algorithm";
    }

    std::string description() const override {
        return "Brief description (Author Year)";
    }

    // Getters/setters for hyperparameters
    void set_param1(double value) { param1_ = value; }
    double get_param1() const { return param1_; }

private:
    double param1_;

    // Helper methods (if needed)
    void helper_function();
};

} // namespace fast_kmeanspp
```

### 3. Create Implementation File

**Location:** `src/algorithms/your_algorithm.cpp`

**Template:**
```cpp
#include "fast_kmeanspp/algorithms/your_algorithm.hpp"
#include "fast_kmeanspp/core/distance.hpp"
#include "fast_kmeanspp/core/random.hpp"
#include <chrono>

namespace fast_kmeanspp {

SeedingResult YourAlgorithmSeeding::initialize(const Dataset& data, int k) {
    // Start timing
    auto start = std::chrono::high_resolution_clock::now();

    SeedingResult result;
    const Index n = data.n_points();
    const Index d = data.n_dims();

    // Validate inputs
    if (k <= 0 || k > n) {
        throw std::invalid_argument("k must be in range [1, n]");
    }

    // Allocate space for centers
    result.centers = Matrix(k, d);

    // ============================================================
    // IMPLEMENT YOUR ALGORITHM HERE
    // ============================================================

    // Example: Sample first center uniformly
    std::uniform_int_distribution<Index> uniform(0, n - 1);
    Index first_idx = uniform(rng_);
    result.centers.row(0) = data.point(first_idx);

    // ... rest of your algorithm ...

    // ============================================================

    // Compute final initialization cost
    Vector min_distances = distance::min_squared_distances(data, result.centers);
    result.initialization_cost = distance::compute_cost(min_distances);

    // Store timing
    auto end = std::chrono::high_resolution_clock::now();
    result.time_seconds = std::chrono::duration<double>(end - start).count();

    return result;
}

// Implement helper functions if needed
void YourAlgorithmSeeding::helper_function() {
    // ...
}

} // namespace fast_kmeanspp
```

### 4. Update CMakeLists.txt

Add your source file to the build:

```cmake
# In CMakeLists.txt, add to SOURCES:
set(SOURCES
    src/core/dataset.cpp
    src/core/distance.cpp
    src/core/random.cpp
    src/algorithms/lloyd.cpp
    src/algorithms/base_seeding.cpp
    src/algorithms/kmeans_plus_plus.cpp
    src/algorithms/your_algorithm.cpp  # ADD THIS LINE
)
```

### 5. Register in Factory

**File:** `src/algorithms/base_seeding.cpp`

Add your algorithm to the factory function:

```cpp
#include "fast_kmeanspp/algorithms/your_algorithm.hpp"

SeedingPtr create_seeding(const std::string& algorithm_name, unsigned int random_state) {
    if (algorithm_name == "k-means++" || algorithm_name == "kmeans++") {
        return std::make_shared<KMeansPlusPlusSeeding>(random_state);
    }
    else if (algorithm_name == "your-algorithm") {  // ADD THIS
        return std::make_shared<YourAlgorithmSeeding>(random_state);
    }

    throw std::invalid_argument("Unknown seeding algorithm: " + algorithm_name);
}
```

### 6. Add Python Bindings

**File:** `python/bindings.cpp`

Expose your class to Python:

```cpp
#include "fast_kmeanspp/algorithms/your_algorithm.hpp"

PYBIND11_MODULE(_fast_kmeanspp, m) {
    // ... existing bindings ...

    // YourAlgorithmSeeding
    py::class_<YourAlgorithmSeeding, BaseSeeding, std::shared_ptr<YourAlgorithmSeeding>>(
        m, "YourAlgorithmSeeding"
    )
        .def(py::init<unsigned int, double>(),
             py::arg("random_state") = 0,
             py::arg("param1") = default_value)
        .def("initialize", &YourAlgorithmSeeding::initialize)
        .def("name", &YourAlgorithmSeeding::name)
        .def("description", &YourAlgorithmSeeding::description)
        .def("set_param1", &YourAlgorithmSeeding::set_param1)
        .def("get_param1", &YourAlgorithmSeeding::get_param1);
}
```

### 7. Update Python Package

**File:** `python/fast_kmeanspp/__init__.py`

Export your algorithm:

```python
from fast_kmeanspp._fast_kmeanspp import (
    # ... existing exports ...
    YourAlgorithmSeeding,  # ADD THIS
)

__all__ = [
    # ... existing ...
    "YourAlgorithmSeeding",  # ADD THIS
]
```

**File:** `python/fast_kmeanspp/sklearn_wrapper.py`

Add to available algorithms:

```python
def available_algorithms():
    """Return list of available initialization algorithms."""
    return [
        "k-means++",
        "kmeans++",
        "your-algorithm",  # ADD THIS
    ]
```

### 8. Build and Test

```bash
# Rebuild the package
pip install -e . --force-reinstall

# Test import
python -c "from fast_kmeanspp import YourAlgorithmSeeding; print('Success!')"

# Test with sklearn wrapper
python -c "from fast_kmeanspp import KMeans; km = KMeans(init='your-algorithm'); print('Success!')"
```

### 9. Run Benchmarks

```bash
# Test with benchmark framework
python experiments/benchmarks/benchmark_initialization.py
```

Or write a custom test:

```python
from fast_kmeanspp import KMeans
import numpy as np

X = np.random.randn(10000, 50)
kmeans = KMeans(n_clusters=10, init='your-algorithm', random_state=42)
kmeans.fit(X)

print(f"Init time: {kmeans.initialization_time_:.4f}s")
print(f"Final cost: {kmeans.inertia_:.2f}")
```

### 10. Update Documentation

**README.md:**
- Move algorithm from "Coming Soon" to "Currently Implemented"
- Add any special notes about usage

**Your implementation file:**
- Add detailed comments explaining non-obvious steps
- Reference specific sections of the paper

## Common Patterns

### Pattern 1: D²-Sampling

Most algorithms use D²-sampling (sample proportional to squared distance):

```cpp
#include "fast_kmeanspp/core/random.hpp"
#include "fast_kmeanspp/core/distance.hpp"

// Compute distances to nearest existing center
Vector min_distances = distance::min_squared_distances(data, current_centers);

// Sample next center using D²-sampling
Index next_idx = random::d2_sample(min_distances, rng_);
```

### Pattern 2: Uniform Sampling

Sample k points uniformly without replacement:

```cpp
#include "fast_kmeanspp/core/random.hpp"

IndexVector sampled = random::sample_uniform(n, k, rng_);
for (int i = 0; i < k; ++i) {
    result.centers.row(i) = data.point(sampled[i]);
}
```

### Pattern 3: Weighted Sampling

Sample with custom weights:

```cpp
#include "fast_kmeanspp/core/random.hpp"

Vector weights(n);
// ... compute weights ...

Index sampled = random::sample_discrete(weights, rng_);
```

### Pattern 4: Coreset Construction

Build a weighted coreset:

```cpp
struct WeightedPoint {
    RowVector point;
    Scalar weight;
};

std::vector<WeightedPoint> coreset;
// ... build coreset ...

// Sample from coreset instead of full dataset
```

## Available Utilities

### Distance Functions

```cpp
#include "fast_kmeanspp/core/distance.hpp"

// Squared Euclidean distance between two points
Scalar dist = distance::squared_euclidean(point_a, point_b);

// Distances from all points to one center
Vector dists = distance::squared_distances_to_center(data, center);

// Min distance to nearest center for all points
Vector min_dists = distance::min_squared_distances(data, centers);

// Cluster assignments
IndexVector labels = distance::assign_clusters(data, centers);

// Total clustering cost
Scalar cost = distance::compute_cost(data, centers);
```

### Random Sampling

```cpp
#include "fast_kmeanspp/core/random.hpp"

// D²-sampling (k-means++ style)
Index idx = random::d2_sample(squared_distances, rng_);

// Uniform sampling without replacement
IndexVector samples = random::sample_uniform(n, k, rng_);

// Weighted discrete sampling
Index idx = random::sample_discrete(weights, rng_);
```

### Dataset Access

```cpp
// Number of points and dimensions
Index n = data.n_points();
Index d = data.n_dims();

// Get single point (returns RowVector)
RowVector point = data.point(i);

// Access underlying matrix (n x d)
const Matrix& mat = data.data();
```

## Testing Checklist

- [ ] Algorithm compiles without warnings
- [ ] Basic functionality test (small dataset)
- [ ] Large dataset test (10k+ points)
- [ ] High-dimensional test (100+ dims)
- [ ] Large k test (k=100+)
- [ ] Random state reproducibility
- [ ] Compare with paper's claimed complexity
- [ ] Benchmark against k-means++ baseline
- [ ] Memory usage is reasonable
- [ ] No memory leaks (valgrind)

## Performance Tips

1. **Use Eigen operations** - They're SIMD-optimized
2. **Add OpenMP** for loops over points when n > 10000:
   ```cpp
   #pragma omp parallel for if(n > 10000)
   ```
3. **Minimize allocations** in hot loops
4. **Use .noalias()** for Eigen assignments when appropriate
5. **Profile** with `perf` or `gprof` if slower than expected

## Common Pitfalls

1. **Forgetting to seed RNG** - Use `rng_` member, not a new RNG
2. **Not computing final cost** - Always compute `initialization_cost`
3. **Not timing correctly** - Use chrono, measure only algorithm time
4. **Empty clusters** - Some algorithms may select duplicate centers
5. **Integer overflow** - Use `Index` type, not `int` for large n

## Example: k-means|| (Parallel k-means++)

See how the baseline k-means++ is implemented in:
- `include/fast_kmeanspp/algorithms/kmeans_plus_plus.hpp`
- `src/algorithms/kmeans_plus_plus.cpp`

For k-means||, you would:
1. Sample l = O(k) centers per iteration (not just 1)
2. Use oversampling to parallelize
3. Then reduce to k centers with weighted k-means++

## Questions?

Check existing implementations or refer to:
- `PROJECT_OVERVIEW.md` - High-level architecture
- `README.md` - User documentation
- Paper PDFs in `papers/` directory

---

**Ready to implement?** Pick a paper from `papers/` and start coding! 🚀
