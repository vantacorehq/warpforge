#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <limits>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

__global__ void copy_kernel(const float* input, float* output, std::size_t count) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) output[index] = input[index];
}

__global__ void strided_gather_kernel(const float* input, float* output,
                                      std::size_t count, std::size_t stride) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) output[index] = input[index * stride];
}

struct DeviceBuffer {
    float* pointer{};
    explicit DeviceBuffer(std::size_t count) {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
            throw std::overflow_error("device buffer size overflow");
        }
        check(cudaMalloc(reinterpret_cast<void**>(&pointer), count * sizeof(float)), "cudaMalloc");
    }
    ~DeviceBuffer() noexcept { if (pointer) (void)cudaFree(pointer); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

struct EventPair {
    cudaEvent_t start{}, stop{};
    EventPair() {
        check(cudaEventCreate(&start), "cudaEventCreate(start)");
        try {
            check(cudaEventCreate(&stop), "cudaEventCreate(stop)");
        } catch (...) {
            (void)cudaEventDestroy(start);
            start = nullptr;
            throw;
        }
    }
    ~EventPair() noexcept {
        if (start) (void)cudaEventDestroy(start);
        if (stop) (void)cudaEventDestroy(stop);
    }
};

struct Timing {
    double p50_ms{};
    double p99_ms{};
};

template <typename Launch>
Timing measure_ms(Launch&& launch, int repetitions = 20, int samples = 21) {
    EventPair events;
    for (int i = 0; i < 5; ++i) launch();
    check(cudaDeviceSynchronize(), "warmup synchronize");
    std::vector<double> timings;
    timings.reserve(static_cast<std::size_t>(samples));
    for (int sample = 0; sample < samples; ++sample) {
        check(cudaEventRecord(events.start), "record start");
        for (int i = 0; i < repetitions; ++i) launch();
        check(cudaEventRecord(events.stop), "record stop");
        check(cudaEventSynchronize(events.stop), "synchronize stop");
        float elapsed{};
        check(cudaEventElapsedTime(&elapsed, events.start, events.stop), "elapsed time");
        timings.push_back(static_cast<double>(elapsed) / repetitions);
    }
    std::sort(timings.begin(), timings.end());
    return Timing{timings[timings.size() / 2], timings.back()};
}

void validate(const std::vector<float>& actual, const std::vector<float>& expected) {
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != expected[i]) {
            throw std::runtime_error("kernel validation failed at index " + std::to_string(i));
        }
    }
}

void report(const char* name, Timing timing, std::size_t bytes) {
    if (!std::isfinite(timing.p50_ms) || !std::isfinite(timing.p99_ms)
        || timing.p50_ms <= 0.0 || timing.p99_ms <= 0.0) {
        throw std::runtime_error("CUDA event timer returned a non-positive or non-finite duration");
    }
    const double p50_seconds = timing.p50_ms / 1000.0;
    const double p99_seconds = timing.p99_ms / 1000.0;
    const double p50_gib_per_second = static_cast<double>(bytes) / p50_seconds / (1024.0 * 1024.0 * 1024.0);
    const double p99_gib_per_second = static_cast<double>(bytes) / p99_seconds / (1024.0 * 1024.0 * 1024.0);
    std::cout << "{\"kernel\":\"" << name << "\",\"milliseconds\":"
              << timing.p50_ms << ",\"milliseconds_p99\":" << timing.p99_ms
              << ",\"effective_GiB_s\":" << p50_gib_per_second
              << ",\"effective_GiB_s_p99\":" << p99_gib_per_second << "}\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::size_t count = 1U << 24;
        if (argc > 1) {
            std::size_t parsed = 0;
            const std::string argument(argv[1]);
            count = static_cast<std::size_t>(std::stoull(argument, &parsed));
            if (parsed != argument.size()) throw std::invalid_argument("element count must be an integer");
        }
        if (count < 1024 || count > (static_cast<std::size_t>(1) << 30)) {
            throw std::invalid_argument("element count must be in [1024, 2^30]");
        }

        int device{};
        check(cudaGetDevice(&device), "cudaGetDevice");
        cudaDeviceProp properties{};
        check(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");

        std::vector<float> host_input(count);
        std::vector<float> host_output(count, -1.0F);
        std::vector<float> expected(count);
        for (std::size_t i = 0; i < count; ++i) host_input[i] = expected[i] = static_cast<float>(i % 251);
        DeviceBuffer input(count), output(count);
        check(cudaMemcpy(input.pointer, host_input.data(), count * sizeof(float), cudaMemcpyHostToDevice), "copy input");

        constexpr unsigned threads = 256;
        const unsigned blocks = static_cast<unsigned>((count + threads - 1) / threads);
        const double copy_ms = measure_ms([&] {
            copy_kernel<<<blocks, threads>>>(input.pointer, output.pointer, count);
            check(cudaGetLastError(), "copy kernel launch");
        });
        check(cudaMemcpy(host_output.data(), output.pointer, count * sizeof(float), cudaMemcpyDeviceToHost), "copy output");
        validate(host_output, expected);
        report("copy", copy_ms, count * sizeof(float) * 2);

        constexpr std::size_t stride = 8;
        const std::size_t gather_count = count / stride;
        std::vector<float> gather_expected(gather_count), gather_output(gather_count);
        for (std::size_t i = 0; i < gather_count; ++i) gather_expected[i] = host_input[i * stride];
        const auto gather_blocks = static_cast<unsigned>((gather_count + threads - 1) / threads);
        const double gather_ms = measure_ms([&] {
            strided_gather_kernel<<<gather_blocks, threads>>>(input.pointer, output.pointer, gather_count, stride);
            check(cudaGetLastError(), "gather kernel launch");
        });
        check(cudaMemcpy(gather_output.data(), output.pointer, gather_count * sizeof(float), cudaMemcpyDeviceToHost), "copy gather output");
        validate(gather_output, gather_expected);
        report("strided_gather_x8", gather_ms, gather_count * sizeof(float) * 2);

        std::cerr << "device=" << properties.name << " compute_capability="
                  << properties.major << '.' << properties.minor << " elements=" << count << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "warpforge_cuda_bench: " << error.what() << '\n';
        return 1;
    }
}
