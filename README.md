# warpforge

**CUDA C++ memory-access analysis and kernel benchmarking.**

Warpforge combines a portable warp-transaction model with executable CUDA microbenchmarks. It quantifies how lane address patterns map to memory sectors, then measures real kernel latency and effective bandwidth on an available NVIDIA GPU.

## Capabilities

- Model active-lane loads against fixed-size memory sectors.
- Report lane-requested bytes, unique byte coverage, sectors touched, transferred bytes, and sector utilization.
- Compare coalesced, broadcast, and strided access patterns from a command-line interface.
- Build CUDA copy and strided-gather kernels when the CUDA compiler and toolkit are available.
- Validate benchmark output against a host reference before reporting measurements.
- Run the portable analysis core and tests without CUDA hardware or a CUDA toolkit.

## Build

Requires CMake 3.24+ and a C++20 compiler.

```sh
cmake -S . -B build -DWARPFORGE_ENABLE_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

To include the CUDA benchmark, use a CUDA-enabled developer environment and leave `WARPFORGE_ENABLE_CUDA` enabled:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
./build/warpforge_cuda_bench
```

CMake adds the CUDA target only when it detects a CUDA compiler and the CUDA Toolkit.

## Analyze a warp access pattern

```sh
./build/warpforge analyze --lanes 32 --width 4 --stride 4 --sector 32
./build/warpforge analyze --lanes 32 --width 4 --stride 32 --sector 32
```

The first pattern models contiguous 4-byte lane accesses. The second models a 32-byte stride. Output is one JSON object suitable for scripting:

```json
{"active_lanes":32,"requested_bytes":128,"unique_requested_bytes":128,"sectors_touched":4,"transferred_bytes":128,"transaction_efficiency":1}
```

`requested_bytes` counts every active lane request, including duplicate addresses. `unique_requested_bytes` is the union of requested byte ranges. `transaction_efficiency` is that unique byte coverage divided by modeled transferred bytes. This is a sector-utilization model, not a substitute for hardware-counter measurements; actual transactions depend on GPU architecture, cache policy, instruction width, and memory path.

## CUDA benchmark output

`warpforge_cuda_bench [element_count]` runs validated copy and 8x-strided gather kernels. It emits one JSON record per kernel to stdout and device metadata to stderr. Effective bandwidth counts the logical bytes read and written by each benchmark operation. Results are measurements for the current device and run configuration, not portable performance claims.

## Project layout

- `include/warpforge/memory_model.hpp` — portable sector accounting model.
- `src/main.cpp` — command-line analysis interface.
- `cuda/benchmark.cu` — CUDA kernels, event timing, and output validation.
- `tests/memory_model_test.cpp` — coalescing, striding, broadcast, partial-warp, boundary, and invalid-input tests.

## License

MIT
