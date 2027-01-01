# warpforge

[![CI](https://github.com/vantacorehq/warpforge/actions/workflows/ci.yml/badge.svg)](https://github.com/vantacorehq/warpforge/actions/workflows/ci.yml) ![CUDA C++](https://img.shields.io/badge/CUDA-C%2B%2B-76B900?logo=nvidia&logoColor=white) ![License: MIT](https://img.shields.io/badge/License-MIT-8A7BDA)

<p align="center">
  <img src="docs/architecture.svg" alt="GPU memory analysis" width="100%">
</p>
**CUDA C++ memory-access analysis and kernel benchmarking.**

Warpforge combines portable warp-level models with executable CUDA microbenchmarks. It quantifies how lane address patterns map to global-memory sectors and shared-memory banks, analyzes branch-path divergence, and measures real kernel latency on an available NVIDIA GPU.

## Analysis engines

### Global-memory sector model

Models one warp memory instruction and reports active lanes, lane-requested bytes, unique byte coverage, sectors touched, modeled transferred bytes, and sector utilization.

```sh
warpforge analyze --lanes 32 --width 4 --stride 4 --sector 32
warpforge analyze --lanes 32 --width 4 --stride 32 --sector 32
warpforge analyze --lanes 32 --active-lanes 7 --width 4 --stride 4
```

Addresses are byte addresses. Each active lane performs one access of the selected width. Unaligned accesses crossing sector boundaries are counted in every sector they touch.

### Shared-memory bank model

Models one 32-bit word access per active lane. Equal word addresses are broadcasts; distinct words mapping to the same bank are conflicts.

```sh
warpforge analyze-shared --lanes 32 --stride 1 --banks 32
warpforge analyze-shared --lanes 32 --stride 2 --banks 32
warpforge analyze-shared --lanes 32 --stride 32 --banks 32
```

The output reports banks used, maximum conflict degree, and total excess bank accesses. The default model uses 32 banks and 32-bit word addressing; hardware behavior can vary with architecture and access width.

### Warp branch divergence

Groups lanes by branch-path identifier and estimates lane utilization when distinct paths execute serially.

```sh
warpforge analyze-divergence --lanes 32 --stride 32
warpforge analyze-divergence --lanes 32 --stride 16
warpforge analyze-divergence --lanes 32 --stride 1
```

Here, `--stride` is the number of consecutive lanes assigned to each synthetic path. The output reports distinct paths, maximum lanes on one path, and path execution efficiency. This is a structural lane-utilization model, not a cycle-accurate prediction of compiler-generated control flow or GPU execution time.

`--active-lanes` limits the enabled lanes from lane zero upward and accepts values from zero through `--lanes`. This models partial and empty warps without changing the address or path pattern.

All analysis commands emit one JSON object to stdout.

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

`warpforge_cuda_bench [element_count]` runs validated copy and 8x-strided gather kernels. Each kernel is measured over 21 event-timed samples (20 launches per sample) and emits p50/p99 latency and effective bandwidth. It emits one JSON record per kernel to stdout and device metadata to stderr. Effective bandwidth counts logical bytes read and written by each operation. Results describe the current device and run configuration; they are not portable performance claims.

## Layout

- `include/warpforge/memory_model.hpp` — global-memory sector accounting.
- `include/warpforge/shared_memory.hpp` — shared-memory bank-conflict model.
- `include/warpforge/divergence.hpp` — warp branch-path analysis.
- `src/main.cpp` — JSON command-line interface.
- `cuda/benchmark.cu` — CUDA kernels, event timing, and output validation.
- `tests/` — deterministic model tests and CLI validation in CI.

## License

MIT
