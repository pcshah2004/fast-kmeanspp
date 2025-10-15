#include "fast_kmeanspp/core/distance.hpp"
#include <limits>

namespace fast_kmeanspp {
namespace distance {

Vector squared_distances_to_center(const Dataset& data, const RowVector& center) {
    const Index n = data.n_points();
    Vector distances(n);

    // Eigen's broadcasting and vectorization handle this efficiently
    #pragma omp parallel for if(n > 10000)
    for (Index i = 0; i < n; ++i) {
        distances[i] = (data.data().row(i) - center).squaredNorm();
    }

    return distances;
}

Vector min_squared_distances(const Dataset& data, const Matrix& centers) {
    const Index n = data.n_points();
    const Index k = centers.rows();
    Vector min_dists(n);
    min_dists.setConstant(std::numeric_limits<Scalar>::max());

    // For each center, update minimum distances
    for (Index j = 0; j < k; ++j) {
        #pragma omp parallel for if(n > 10000)
        for (Index i = 0; i < n; ++i) {
            Scalar dist = (data.data().row(i) - centers.row(j)).squaredNorm();
            if (dist < min_dists[i]) {
                min_dists[i] = dist;
            }
        }
    }

    return min_dists;
}

IndexVector assign_clusters(const Dataset& data, const Matrix& centers) {
    const Index n = data.n_points();
    const Index k = centers.rows();
    IndexVector labels(n);

    #pragma omp parallel for if(n > 10000)
    for (Index i = 0; i < n; ++i) {
        Scalar min_dist = std::numeric_limits<Scalar>::max();
        Index best_cluster = 0;

        for (Index j = 0; j < k; ++j) {
            Scalar dist = (data.data().row(i) - centers.row(j)).squaredNorm();
            if (dist < min_dist) {
                min_dist = dist;
                best_cluster = j;
            }
        }

        labels[i] = best_cluster;
    }

    return labels;
}

Scalar compute_cost(const Dataset& data, const Matrix& centers) {
    Vector min_dists = min_squared_distances(data, centers);
    return min_dists.sum();
}

} // namespace distance
} // namespace fast_kmeanspp
