find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

# Python module
pybind11_add_module(_fast_kmeanspp bindings.cpp)

target_link_libraries(_fast_kmeanspp PRIVATE
    fast_kmeanspp_static
    fast_kmeanspp_core
)

# Install the module
install(TARGETS _fast_kmeanspp
    LIBRARY DESTINATION fast_kmeanspp
)
