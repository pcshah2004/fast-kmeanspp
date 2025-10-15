#pragma once

#include <Eigen/Dense>
#include <vector>
#include <random>

namespace fast_kmeanspp {

// Type aliases for clarity and flexibility
using Scalar = double;
using Index = int64_t;

// Matrix types (row-major for cache efficiency)
using Matrix = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Vector = Eigen::VectorXd;
using RowVector = Eigen::RowVectorXd;

// Index vectors
using IndexVector = std::vector<Index>;

// Random number generator
using RNG = std::mt19937_64;

// Results structure for seeding
struct SeedingResult {
    Matrix centers;              // k x d matrix of initial centers
    double initialization_cost;  // Sum of squared distances
    double time_seconds;         // Time taken for initialization
    IndexVector center_indices;  // Optional: indices of selected points (if applicable)

    SeedingResult() : initialization_cost(0.0), time_seconds(0.0) {}
};

// Results structure for full k-means
struct KMeansResult {
    Matrix centers;              // k x d matrix of final centers
    IndexVector labels;          // n-length vector of cluster assignments
    double final_cost;           // Final clustering cost
    double initialization_time;  // Time for seeding
    double refinement_time;      // Time for Lloyd iterations
    int iterations;              // Number of Lloyd iterations

    KMeansResult() : final_cost(0.0), initialization_time(0.0),
                     refinement_time(0.0), iterations(0) {}
};

} // namespace fast_kmeanspp
