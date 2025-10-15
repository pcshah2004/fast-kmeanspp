#pragma once

#include "fast_kmeanspp/core/types.hpp"
#include "fast_kmeanspp/core/dataset.hpp"
#include <cmath>

namespace fast_kmeanspp {
namespace distance {

/**
 * Compute squared Euclidean distance between two points.
 * Optimized with Eigen vectorization (will use SIMD automatically).
 */
inline Scalar squared_euclidean(const RowVector& a, const RowVector& b) {
    return (a - b).squaredNorm();
}

/**
 * Compute squared distances from all points to a single center.
 * @param data Dataset of n points
 * @param center Single d-dimensional center
 * @return Vector of n squared distances
 */
Vector squared_distances_to_center(const Dataset& data, const RowVector& center);

/**
 * Compute minimum squared distance from each point to nearest center.
 * @param data Dataset of n points
 * @param centers Matrix of k centers (k x d)
 * @return Vector of n minimum squared distances
 */
Vector min_squared_distances(const Dataset& data, const Matrix& centers);

/**
 * Compute cluster assignments (nearest center for each point).
 * @param data Dataset of n points
 * @param centers Matrix of k centers (k x d)
 * @return Vector of n cluster indices [0, k-1]
 */
IndexVector assign_clusters(const Dataset& data, const Matrix& centers);

/**
 * Compute total clustering cost (sum of squared distances to nearest centers).
 * @param data Dataset of n points
 * @param centers Matrix of k centers (k x d)
 * @return Total cost
 */
Scalar compute_cost(const Dataset& data, const Matrix& centers);

/**
 * Compute clustering cost given precomputed distances.
 * @param min_distances Vector of n minimum squared distances
 * @return Total cost (sum)
 */
inline Scalar compute_cost(const Vector& min_distances) {
    return min_distances.sum();
}

} // namespace distance
} // namespace fast_kmeanspp
