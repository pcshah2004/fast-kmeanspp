# Build Instructions for fast-kmeanspp

## Prerequisites

### macOS
```bash
# Install Xcode Command Line Tools
xcode-select --install

# Install dependencies via Homebrew
brew install cmake eigen pybind11

# Install Python dependencies
pip install numpy scikit-learn scipy
```

### Ubuntu/Debian
```bash
# Install build tools
sudo apt-get update
sudo apt-get install build-essential cmake

# Install dependencies
sudo apt-get install libeigen3-dev pybind11-dev

# Install Python dependencies
pip install numpy scikit-learn scipy
```

### Verify Dependencies
```bash
# Check CMake version (need 3.15+)
cmake --version

# Check Eigen installation
pkg-config --modversion eigen3

# Check pybind11
python -c "import pybind11; print(pybind11.__version__)"
```

## Building the Project

### Quick Build (Recommended)
```bash
cd fast-kmeanspp
pip install -e .
```

This will:
1. Run CMake to configure the build
2. Compile the C++ library
3. Build Python bindings
4. Install in development mode

### Manual Build (Advanced)
```bash
# Create build directory
mkdir build && cd build

# Configure with CMake
cmake .. -DCMAKE_BUILD_TYPE=Release

# Build
make -j4

# Install Python package
cd ..
pip install -e .
```

### Build Options

```bash
# Debug build (with symbols, no optimization)
cmake .. -DCMAKE_BUILD_TYPE=Debug

# Disable OpenMP
cmake .. -DUSE_OPENMP=OFF

# Build without Python bindings
cmake .. -DBUILD_PYTHON_BINDINGS=OFF

# Custom compiler
cmake .. -DCMAKE_CXX_COMPILER=g++-11
```

## Verify Installation

```bash
# Test import
python -c "from fast_kmeanspp import KMeans; print('✓ Import successful')"

# Test basic functionality
python -c "
from fast_kmeanspp import KMeans
import numpy as np
X = np.random.randn(100, 10)
km = KMeans(n_clusters=5, init='k-means++')
km.fit(X)
print('✓ Basic test passed')
"

# Run examples
python examples/quick_start.py
```

## Common Issues

### Issue: "eigen3 not found"
```bash
# macOS
brew install eigen

# Ubuntu
sudo apt-get install libeigen3-dev

# Or specify path manually
cmake .. -DEIGEN3_INCLUDE_DIR=/path/to/eigen3
```

### Issue: "pybind11 not found"
```bash
# Install via pip
pip install pybind11

# Or via package manager
brew install pybind11  # macOS
sudo apt-get install pybind11-dev  # Ubuntu
```

### Issue: "Python.h not found"
```bash
# macOS
brew install python@3.11

# Ubuntu
sudo apt-get install python3-dev
```

### Issue: Compilation errors with OpenMP
```bash
# Disable OpenMP
pip install -e . --config-settings=cmake.args="-DUSE_OPENMP=OFF"
```

## Rebuild After Changes

```bash
# After modifying C++ code
pip install -e . --force-reinstall --no-deps

# Clean rebuild
rm -rf build/
pip install -e . --force-reinstall
```

## Performance Build

For maximum performance:
```bash
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_FLAGS="-O3 -march=native -DNDEBUG" \
    -DUSE_OPENMP=ON

make -j$(nproc)
pip install -e .
```

## Development Build

For development with debugging:
```bash
cmake .. \
    -DCMAKE_BUILD_TYPE=Debug \
    -DCMAKE_CXX_FLAGS="-g -O0 -Wall -Wextra" \
    -DUSE_OPENMP=OFF

make -j4
pip install -e .
```

## Next Steps

After successful build:

1. **Run examples:**
   ```bash
   python examples/quick_start.py
   ```

2. **Run benchmarks:**
   ```bash
   python experiments/benchmarks/benchmark_initialization.py
   ```

3. **Read documentation:**
   - `README.md` - User guide
   - `PROJECT_OVERVIEW.md` - Architecture overview
   - `ADDING_ALGORITHMS.md` - How to add new algorithms

4. **Implement algorithms:**
   - Pick a paper from `papers/` directory
   - Follow `ADDING_ALGORITHMS.md` guide
   - Start with k-means|| or lightweight coresets

## Help

If you encounter issues:
1. Check CMake output for specific errors
2. Verify all prerequisites are installed
3. Try a clean rebuild: `rm -rf build/`
4. Check compiler compatibility (need C++17)

Enjoy building fast k-means++ algorithms! 🚀
