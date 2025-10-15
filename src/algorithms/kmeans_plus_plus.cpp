#include "fast_kmeanspp/algorithms/kmeans_plus_plus.hpp"
#include "fast_kmeanspp/core/distance.hpp"
#include "fast_kmeanspp/core/random.hpp"
#include <chrono>
#include <limits>

namespace fast_kmeanspp {

SeedingResult KMeansPlusPlusSeeding::initialize(const Dataset& data, int k) {
    auto start = std::chrono::high_resolution_clock::now();

    SeedingResult result;
    const Index n = data.n_points();
    const Index d = data.n_dims();

    if (k <= 0 || k > n) {
        throw std::invalid_argument("k must be in range [1, n]");
    }

    // Allocate space for centers
    result.centers = Matrix(k, d);
    result.center_indices.reserve(k);

    // Initialize minimum distances to infinity
    Vector min_distances(n);
    min_distances.setConstant(std::numeric_limits<Scalar>::max());

    // Step 1: Choose first center uniformly at random
    std::uniform_int_distribution<Index> uniform(0, n - 1);
    Index first_idx = uniform(rng_);
    result.centers.row(0) = data.point(first_idx);
    result.center_indices.push_back(first_idx);

    // Update distances to first center
    min_distances = distance::squared_distances_to_center(data, result.centers.row(0));

    // Step 2: Iteratively sample remaining centers using D² sampling
    for (int i = 1; i < k; ++i) {
        // Sample next center proportional to squared distances
        Index next_idx = random::d2_sample(min_distances, rng_);
        result.centers.row(i) = data.point(next_idx);
        result.center_indices.push_back(next_idx);

        // Update minimum distances to nearest center
        if (i < k - 1) {  // No need to update on last iteration
            Vector distances_to_new = distance::squared_distances_to_center(
                data, result.centers.row(i)
            );

            // Update minimum distances
            #pragma omp parallel for if(n > 10000)
            for (Index j = 0; j < n; ++j) {
                if (distances_to_new[j] < min_distances[j]) {
                    min_distances[j] = distances_to_new[j];
                }
            }
        }
    }

    // Compute final initialization cost
    min_distances = distance::min_squared_distances(data, result.centers);
    result.initialization_cost = distance::compute_cost(min_distances);

    auto end = std::chrono::high_resolution_clock::now();
    result.time_seconds = std::chrono::duration<double>(end - start).count();

    return result;
}

} // namespace fast_kmeanspp
