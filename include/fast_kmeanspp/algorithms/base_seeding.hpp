#pragma once

#include "fast_kmeanspp/core/types.hpp"
#include "fast_kmeanspp/core/dataset.hpp"
#include <memory>
#include <string>

namespace fast_kmeanspp {

/**
 * Abstract base class for all k-means initialization (seeding) algorithms.
 *
 * This is the core extensibility point: each paper's algorithm inherits from this
 * and implements the initialize() method with its specific seeding strategy.
 */
class BaseSeeding {
public:
    explicit BaseSeeding(unsigned int random_state = 0)
        : random_state_(random_state), rng_(random_state) {}

    virtual ~BaseSeeding() = default;

    /**
     * Main method: Initialize k cluster centers from dataset.
     * This is where each algorithm implements its unique seeding strategy.
     *
     * @param data Input dataset (n points, d dimensions)
     * @param k Number of clusters
     * @return SeedingResult containing centers, cost, timing, etc.
     */
    virtual SeedingResult initialize(const Dataset& data, int k) = 0;

    /**
     * Get algorithm name for identification and benchmarking.
     */
    virtual std::string name() const = 0;

    /**
     * Get algorithm description/citation.
     */
    virtual std::string description() const { return ""; }

    /**
     * Set random state for reproducibility.
     */
    void set_random_state(unsigned int seed) {
        random_state_ = seed;
        rng_.seed(seed);
    }

    /**
     * Get current random state.
     */
    unsigned int get_random_state() const { return random_state_; }

protected:
    unsigned int random_state_;
    RNG rng_;
};

/**
 * Shared pointer type for algorithms (useful for Python bindings).
 */
using SeedingPtr = std::shared_ptr<BaseSeeding>;

/**
 * Factory function signature for creating seeding algorithms by name.
 */
SeedingPtr create_seeding(const std::string& algorithm_name, unsigned int random_state = 0);

} // namespace fast_kmeanspp
