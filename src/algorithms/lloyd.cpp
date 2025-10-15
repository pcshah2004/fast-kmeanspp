#include "fast_kmeanspp/algorithms/lloyd.hpp"
#include "fast_kmeanspp/core/distance.hpp"
#include <chrono>
#include <iostream>

namespace fast_kmeanspp {

KMeansResult LloydRefinement::refine(const Dataset& data, const Matrix& initial_centers) {
    auto start = std::chrono::high_resolution_clock::now();

    KMeansResult result;
    result.centers = initial_centers;

    const Index n = data.n_points();
    const Index k = initial_centers.rows();

    double prev_cost = std::numeric_limits<double>::max();

    for (int iter = 0; iter < max_iter_; ++iter) {
        // Assignment step
        result.labels = distance::assign_clusters(data, result.centers);

        // Compute current cost
        Vector min_dists = distance::min_squared_distances(data, result.centers);
        double current_cost = distance::compute_cost(min_dists);

        // Check convergence
        double relative_change = std::abs(current_cost - prev_cost) / (prev_cost + 1e-10);
        if (relative_change < tol_) {
            result.iterations = iter + 1;
            result.final_cost = current_cost;
            break;
        }

        // Update step
        result.centers = update_centers(data, result.labels, k);
        prev_cost = current_cost;
        result.iterations = iter + 1;
    }

    // Final cost
    result.final_cost = distance::compute_cost(data, result.centers);

    auto end = std::chrono::high_resolution_clock::now();
    result.refinement_time = std::chrono::duration<double>(end - start).count();

    return result;
}

Matrix LloydRefinement::update_centers(const Dataset& data, const IndexVector& labels, int k) {
    const Index n = data.n_points();
    const Index d = data.n_dims();

    Matrix new_centers = Matrix::Zero(k, d);
    std::vector<Index> counts(k, 0);

    // Sum points in each cluster
    for (Index i = 0; i < n; ++i) {
        Index cluster = labels[i];
        new_centers.row(cluster) += data.data().row(i);
        counts[cluster]++;
    }

    // Compute means (handle empty clusters by keeping previous center)
    for (int j = 0; j < k; ++j) {
        if (counts[j] > 0) {
            new_centers.row(j) /= counts[j];
        }
    }

    return new_centers;
}

} // namespace fast_kmeanspp
