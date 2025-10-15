#pragma once

#include "fast_kmeanspp/core/types.hpp"
#include "fast_kmeanspp/core/dataset.hpp"

namespace fast_kmeanspp {

/**
 * Simple Lloyd's algorithm for k-means refinement.
 * NOT the focus of this library - just for completeness and final quality measurement.
 *
 * Takes initial centers from seeding algorithms and refines them.
 */
class LloydRefinement {
public:
    /**
     * Constructor with hyperparameters.
     *
     * @param max_iter Maximum number of iterations
     * @param tol Convergence tolerance (relative change in cost)
     */
    explicit LloydRefinement(int max_iter = 300, double tol = 1e-4)
        : max_iter_(max_iter), tol_(tol) {}

    /**
     * Refine centers using Lloyd's algorithm.
     *
     * @param data Input dataset
     * @param initial_centers Initial centers from seeding (k x d matrix)
     * @return Final centers and convergence info
     */
    KMeansResult refine(const Dataset& data, const Matrix& initial_centers);

    // Getters and setters
    void set_max_iter(int max_iter) { max_iter_ = max_iter; }
    void set_tol(double tol) { tol_ = tol; }
    int get_max_iter() const { return max_iter_; }
    double get_tol() const { return tol_; }

private:
    int max_iter_;
    double tol_;

    /**
     * Update centers given cluster assignments.
     * Centers are mean of assigned points.
     */
    Matrix update_centers(const Dataset& data, const IndexVector& labels, int k);
};

} // namespace fast_kmeanspp
