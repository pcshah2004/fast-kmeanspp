#pragma once

#include "fast_kmeanspp/algorithms/base_seeding.hpp"

namespace fast_kmeanspp {

/**
 * Standard k-means++ algorithm (Arthur & Vassilvitskii, 2007).
 *
 * The baseline algorithm that all others are compared against.
 *
 * Algorithm:
 * 1. Choose first center uniformly at random
 * 2. For each remaining center:
 *    - Compute D²(x) = squared distance to nearest existing center
 *    - Sample next center with probability proportional to D²(x)
 *
 * Time complexity: O(nkd)
 * Approximation: O(log k)-approximation in expectation
 */
class KMeansPlusPlusSeeding : public BaseSeeding {
public:
    explicit KMeansPlusPlusSeeding(unsigned int random_state = 0)
        : BaseSeeding(random_state) {}

    SeedingResult initialize(const Dataset& data, int k) override;

    std::string name() const override {
        return "k-means++";
    }

    std::string description() const override {
        return "Standard k-means++ (Arthur & Vassilvitskii 2007)";
    }
};

} // namespace fast_kmeanspp
