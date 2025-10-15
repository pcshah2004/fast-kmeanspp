#include "fast_kmeanspp/core/random.hpp"
#include <stdexcept>

namespace fast_kmeanspp {
namespace random {

Index sample_discrete(const Vector& weights, RNG& rng) {
    if (weights.size() == 0) {
        throw std::invalid_argument("Weights vector is empty");
    }

    // Compute cumulative sum
    Scalar total = weights.sum();
    if (total <= 0) {
        throw std::invalid_argument("Weights must sum to positive value");
    }

    // Sample uniformly in [0, total)
    std::uniform_real_distribution<Scalar> dist(0.0, total);
    Scalar r = dist(rng);

    // Find index where cumulative sum exceeds r
    Scalar cumsum = 0.0;
    for (Index i = 0; i < weights.size(); ++i) {
        cumsum += weights[i];
        if (cumsum >= r) {
            return i;
        }
    }

    // Fallback (should never reach here due to floating point precision)
    return weights.size() - 1;
}

IndexVector sample_uniform(Index n, Index k, RNG& rng) {
    if (k > n) {
        throw std::invalid_argument("Cannot sample more items than available");
    }

    // Create indices [0, 1, ..., n-1]
    IndexVector indices(n);
    for (Index i = 0; i < n; ++i) {
        indices[i] = i;
    }

    // Fisher-Yates shuffle for first k elements
    for (Index i = 0; i < k; ++i) {
        std::uniform_int_distribution<Index> dist(i, n - 1);
        Index j = dist(rng);
        std::swap(indices[i], indices[j]);
    }

    // Return first k elements
    indices.resize(k);
    return indices;
}

} // namespace random
} // namespace fast_kmeanspp
