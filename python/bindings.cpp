#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>

#include "fast_kmeanspp/core/types.hpp"
#include "fast_kmeanspp/core/dataset.hpp"
#include "fast_kmeanspp/algorithms/base_seeding.hpp"
#include "fast_kmeanspp/algorithms/kmeans_plus_plus.hpp"
#include "fast_kmeanspp/algorithms/lloyd.hpp"

namespace py = pybind11;
using namespace fast_kmeanspp;

PYBIND11_MODULE(_fast_kmeanspp, m) {
    m.doc() = "Fast k-means++ initialization algorithms";

    // SeedingResult
    py::class_<SeedingResult>(m, "SeedingResult")
        .def(py::init<>())
        .def_readwrite("centers", &SeedingResult::centers)
        .def_readwrite("initialization_cost", &SeedingResult::initialization_cost)
        .def_readwrite("time_seconds", &SeedingResult::time_seconds)
        .def_readwrite("center_indices", &SeedingResult::center_indices);

    // KMeansResult
    py::class_<KMeansResult>(m, "KMeansResult")
        .def(py::init<>())
        .def_readwrite("centers", &KMeansResult::centers)
        .def_readwrite("labels", &KMeansResult::labels)
        .def_readwrite("final_cost", &KMeansResult::final_cost)
        .def_readwrite("initialization_time", &KMeansResult::initialization_time)
        .def_readwrite("refinement_time", &KMeansResult::refinement_time)
        .def_readwrite("iterations", &KMeansResult::iterations);

    // Dataset
    py::class_<Dataset>(m, "Dataset")
        .def(py::init<const Matrix&>())
        .def("n_points", &Dataset::n_points)
        .def("n_dims", &Dataset::n_dims)
        .def("data", py::overload_cast<>(&Dataset::data, py::const_))
        .def("point", &Dataset::point);

    // BaseSeeding (abstract)
    py::class_<BaseSeeding, std::shared_ptr<BaseSeeding>>(m, "BaseSeeding")
        .def("initialize", &BaseSeeding::initialize)
        .def("name", &BaseSeeding::name)
        .def("description", &BaseSeeding::description)
        .def("set_random_state", &BaseSeeding::set_random_state)
        .def("get_random_state", &BaseSeeding::get_random_state);

    // KMeansPlusPlusSeeding
    py::class_<KMeansPlusPlusSeeding, BaseSeeding, std::shared_ptr<KMeansPlusPlusSeeding>>(
        m, "KMeansPlusPlusSeeding"
    )
        .def(py::init<unsigned int>(), py::arg("random_state") = 0)
        .def("initialize", &KMeansPlusPlusSeeding::initialize)
        .def("name", &KMeansPlusPlusSeeding::name)
        .def("description", &KMeansPlusPlusSeeding::description);

    // LloydRefinement
    py::class_<LloydRefinement>(m, "LloydRefinement")
        .def(py::init<int, double>(),
             py::arg("max_iter") = 300,
             py::arg("tol") = 1e-4)
        .def("refine", &LloydRefinement::refine)
        .def("set_max_iter", &LloydRefinement::set_max_iter)
        .def("set_tol", &LloydRefinement::set_tol)
        .def("get_max_iter", &LloydRefinement::get_max_iter)
        .def("get_tol", &LloydRefinement::get_tol);

    // Factory function
    m.def("create_seeding", &create_seeding,
          py::arg("algorithm_name"),
          py::arg("random_state") = 0,
          "Create a seeding algorithm by name");
}
