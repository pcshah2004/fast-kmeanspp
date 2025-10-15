#include "fast_kmeanspp/core/dataset.hpp"
#include <cstring>

namespace fast_kmeanspp {

Dataset::Dataset(Matrix&& data) : data_(std::move(data)) {
    if (data_.rows() <= 0 || data_.cols() <= 0) {
        throw std::invalid_argument("Dataset must have positive dimensions");
    }
}

Dataset::Dataset(const Matrix& data) : data_(data) {
    if (data_.rows() <= 0 || data_.cols() <= 0) {
        throw std::invalid_argument("Dataset must have positive dimensions");
    }
}

Dataset::Dataset(const Scalar* data_ptr, Index n, Index d) {
    if (n <= 0 || d <= 0) {
        throw std::invalid_argument("Dataset must have positive dimensions");
    }
    if (data_ptr == nullptr) {
        throw std::invalid_argument("Data pointer cannot be null");
    }

    // Copy data into Eigen matrix
    data_ = Matrix(n, d);
    std::memcpy(data_.data(), data_ptr, n * d * sizeof(Scalar));
}

} // namespace fast_kmeanspp
