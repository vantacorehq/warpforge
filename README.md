# warpforge

**CUDA C++ memory-access analysis and kernel benchmarking.**

Warpforge combines portable warp-level memory models with executable CUDA microbenchmarks. It quantifies how lane address patterns map to global-memory sectors and shared-memory banks, then measures real kernel latency and effective bandwidth on an available NVIDIA GPU.

## Analysis engines

### Global-memory sector model

Models one warp memory instruction and reports active lanes, lane-requested bytes, unique byte coverage, sectors touched, modeled transferred bytes, and sector utilization.

```sh
warpforge analyze --lanes 32 --width 4 --stride 4 --sector 32
warpforge analyze --lanes 32 --width 4 --stride 32 --sector 32
```

The first pattern models contiguous 4-byte lane accesses. The second models a 32-byte stride. The model treats each lane access as a byte range and correctly accounts for unaligned accesses crossing sector boundaries.

### Shared-memory bank model

Models one 32-bit word access per active lane. Equal word addresses are broadcasts; distinct words mapping to the same bank are conflicts.

```sh
warpforge analyze-shared --lanes 32 --stride 1 --banks 32
warpforge analyze-shared --lanes 32 --stride 2 --banks 32
warpforge analyze-shared --lanes 32 --stride 32 --banks 32
```

The output reports banks used, maximum conflict degree, and total excess bank accesses. The default 32-bank model uses the common 32-bit word addressing convention; hardware behavior can vary with architecture and access width.

Both commands emit one JSON object to stdout for scripting.

## Build

Requires CMake 3.24+ and a C++20 compiler.

```sh
cmake -S . -B build -DWARPFORGE_ENABLE_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

To include CUDA benchmarks, use a CUDA-enabled environment and leave `WARPFORGE_ENABLE_CUDA` enabled:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
./build/warpforge_cuda_bench
```

CMake adds the CUDA target only when it detects a CUDA compiler and the CUDA Toolkit.

## CUDA benchmark

`warpforge_cuda_bench [element_count]` runs validated copy and 8x-strided gather kernels. It emits one JSON record per kernel to stdout and device metadata to stderr. Effective bandwidth counts logical bytes read and written by each operation. Results are measurements for the current device and run configuration, not portable performance claims.

## Layout

- `include/warpforge/memory_model.hpp` — global-memory sector accounting.
- `include/warpforge/shared_memory.hpp` — shared-memory bank-conflict model.
- `src/main.cpp` — JSON command-line interface.
- `cuda/benchmark.cu` — CUDA kernels, event timing, and output validation.
- `tests/` — deterministic global-memory and shared-memory model tests.

## License

MIT
