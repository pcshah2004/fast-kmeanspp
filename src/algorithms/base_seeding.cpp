#include "fast_kmeanspp/algorithms/base_seeding.hpp"
#include "fast_kmeanspp/algorithms/kmeans_plus_plus.hpp"
#include <stdexcept>

namespace fast_kmeanspp {

SeedingPtr create_seeding(const std::string& algorithm_name, unsigned int random_state) {
    if (algorithm_name == "k-means++" || algorithm_name == "kmeans++") {
        return std::make_shared<KMeansPlusPlusSeeding>(random_state);
    }
    // Add more algorithms here as they are implemented
    // else if (algorithm_name == "k-means||") {
    //     return std::make_shared<KMeansParallelSeeding>(random_state);
    // }

    throw std::invalid_argument("Unknown seeding algorithm: " + algorithm_name);
}

} // namespace fast_kmeanspp
