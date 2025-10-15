cmake_minimum_required(VERSION 3.15)
project(fast_kmeanspp VERSION 0.1.0 LANGUAGES CXX)

# C++17 standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Build type
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Compiler flags for optimization
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0 -Wall -Wextra -Wpedantic")

# Options
option(BUILD_PYTHON_BINDINGS "Build Python bindings" ON)
option(BUILD_TESTS "Build C++ tests" ON)
option(USE_OPENMP "Enable OpenMP parallelization" ON)

# Find packages
find_package(Eigen3 3.3 REQUIRED NO_MODULE)

if(USE_OPENMP)
    find_package(OpenMP)
    if(OPENMP_FOUND)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
    endif()
endif()

# Include directories
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# Core library (header-only interface + compiled implementations)
add_library(fast_kmeanspp_core INTERFACE)
target_include_directories(fast_kmeanspp_core INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(fast_kmeanspp_core INTERFACE Eigen3::Eigen)

if(OPENMP_FOUND)
    target_link_libraries(fast_kmeanspp_core INTERFACE OpenMP::OpenMP_CXX)
endif()

# Source files for seeding implementations
set(SOURCES
    src/core/dataset.cpp
    src/core/distance.cpp
    src/core/random.cpp
    src/algorithms/lloyd.cpp
    src/algorithms/base_seeding.cpp
    src/algorithms/kmeans_plus_plus.cpp
)

# Static library for linking with Python
add_library(fast_kmeanspp_static STATIC ${SOURCES})
target_link_libraries(fast_kmeanspp_static PUBLIC fast_kmeanspp_core)

# Python bindings
if(BUILD_PYTHON_BINDINGS)
    add_subdirectory(python)
endif()

# Tests
if(BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests/cpp)
endif()

# Install
install(TARGETS fast_kmeanspp_core fast_kmeanspp_static
    EXPORT fast_kmeanspp-targets
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
    INCLUDES DESTINATION include
)

install(DIRECTORY include/fast_kmeanspp
    DESTINATION include
)
