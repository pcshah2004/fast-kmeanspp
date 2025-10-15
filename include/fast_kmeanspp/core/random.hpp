#pragma once

#include "fast_kmeanspp/core/types.hpp"
#include <random>
#include <algorithm>

namespace fast_kmeanspp {
namespace random {

/**
 * Sample a single index according to probability distribution.
 * Uses weighted sampling with probabilities proportional to weights.
 *
 * @param weights Vector of non-negative weights
 * @param rng Random number generator
 * @return Sampled index in [0, weights.size()-1]
 */
Index sample_discrete(const Vector& weights, RNG& rng);

/**
 * Sample k indices uniformly without replacement.
 *
 * @param n Total number of items
 * @param k Number to sample
 * @param rng Random number generator
 * @return Vector of k unique sampled indices
 */
IndexVector sample_uniform(Index n, Index k, RNG& rng);

/**
 * D²-sampling: Sample a single index with probability proportional to squared distances.
 * This is the core operation in k-means++ initialization.
 *
 * @param squared_distances Vector of squared distances
 * @param rng Random number generator
 * @return Sampled index
 */
inline Index d2_sample(const Vector& squared_distances, RNG& rng) {
    return sample_discrete(squared_distances, rng);
}

/**
 * Check if RNG is properly seeded (for debugging).
 */
inline bool is_valid_rng(const RNG& rng) {
    return true;  // std::mt19937_64 is always valid once constructed
}

} // namespace random
} // namespace fast_kmeanspp
