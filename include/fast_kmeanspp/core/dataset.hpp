#pragma once

#include "fast_kmeanspp/core/types.hpp"
#include <memory>
#include <stdexcept>

namespace fast_kmeanspp {

/**
 * Dataset class for efficient storage and access to clustering data.
 * Wraps Eigen matrices with convenient accessors and metadata.
 */
class Dataset {
public:
    /**
     * Construct from existing Eigen matrix (no copy, takes ownership)
     */
    explicit Dataset(Matrix&& data);

    /**
     * Construct from existing Eigen matrix (copy)
     */
    explicit Dataset(const Matrix& data);

    /**
     * Construct from raw pointer (copy data)
     * @param data_ptr Pointer to data in row-major format
     * @param n Number of points
     * @param d Number of dimensions
     */
    Dataset(const Scalar* data_ptr, Index n, Index d);

    // Accessors
    inline Index n_points() const { return data_.rows(); }
    inline Index n_dims() const { return data_.cols(); }

    // Get reference to underlying matrix
    inline const Matrix& data() const { return data_; }
    inline Matrix& data() { return data_; }

    // Get a single point (row)
    inline RowVector point(Index i) const {
        if (i < 0 || i >= n_points()) {
            throw std::out_of_range("Point index out of range");
        }
        return data_.row(i);
    }

    // Get pointer to raw data
    inline const Scalar* raw_data() const { return data_.data(); }

    // Check if dataset is empty
    inline bool empty() const { return data_.size() == 0; }

private:
    Matrix data_;  // n x d matrix
};

} // namespace fast_kmeanspp
