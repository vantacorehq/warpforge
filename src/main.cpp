#include "warpforge/divergence.hpp"
#include "warpforge/memory_model.hpp"
#include "warpforge/shared_memory.hpp"

#include <charconv>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::size_t parse_size(std::string_view text, const char* name, bool allow_zero = false) {
    std::size_t value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || (!allow_zero && value == 0)) {
        throw std::invalid_argument(std::string("invalid ") + name + ": " + std::string(text));
    }
    return value;
}

struct Options {
    std::size_t lanes{32};
    std::size_t width{4};
    std::size_t stride{4};
    std::size_t sector{32};
    std::size_t banks{32};
    std::optional<std::size_t> active_lanes;
};

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 2; i < argc; ++i) {
        const std::string_view key(argv[i]);
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + std::string(key));
        const std::string_view value(argv[++i]);
        if (key == "--lanes") options.lanes = parse_size(value, "lane count");
        else if (key == "--width") options.width = parse_size(value, "access width");
        else if (key == "--stride") options.stride = parse_size(value, "stride");
        else if (key == "--sector") options.sector = parse_size(value, "sector size");
        else if (key == "--banks") options.banks = parse_size(value, "bank count");
        else if (key == "--active-lanes") options.active_lanes = parse_size(value, "active lane count", true);
        else throw std::invalid_argument("unknown option: " + std::string(key));
    }
    if (options.lanes > 1024) throw std::invalid_argument("lane count must not exceed 1024");
    if (options.active_lanes.value_or(options.lanes) > options.lanes) {
        throw std::invalid_argument("active lane count must not exceed lane count");
    }
    if (options.lanes - 1 > static_cast<std::size_t>(-1) / options.stride) {
        throw std::overflow_error("address generation overflow");
    }
    return options;
}

void print_usage() {
    std::cerr << "Usage:\n"
              << "  warpforge analyze --lanes N --width BYTES --stride BYTES [--sector BYTES] [--active-lanes N]\n"
              << "  warpforge analyze-shared --lanes N --stride WORDS [--banks N] [--active-lanes N]\n"
              << "  warpforge analyze-divergence --lanes N --stride LANES_PER_PATH [--active-lanes N]\n";
}

std::vector<std::uint64_t> make_addresses(std::size_t lanes, std::size_t stride) {
    std::vector<std::uint64_t> addresses(lanes);
    for (std::size_t lane = 0; lane < lanes; ++lane) {
        addresses[lane] = static_cast<std::uint64_t>(lane * stride);
    }
    return addresses;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            print_usage();
            return 2;
        }
        const std::string_view command(argv[1]);
        const auto options = parse_options(argc, argv);
        const auto addresses = make_addresses(options.lanes, options.stride);
        std::unique_ptr<bool[]> active(new bool[options.lanes]);
        const auto active_lanes = options.active_lanes.value_or(options.lanes);
        for (std::size_t lane = 0; lane < options.lanes; ++lane) active[lane] = lane < active_lanes;
        const std::span<const bool> mask(active.get(), options.lanes);

        // Keep JSON floating-point metrics round-trippable for downstream tools.
        std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
        if (command == "analyze") {
            const auto metrics = warpforge::analyze_warp_access(
                addresses, mask, options.width, options.sector);
            std::cout << "{\"analysis\":\"global-memory\",\"active_lanes\":" << metrics.active_lanes
                      << ",\"requested_bytes\":" << metrics.requested_bytes
                      << ",\"unique_requested_bytes\":" << metrics.unique_requested_bytes
                      << ",\"sectors_touched\":" << metrics.sectors_touched
                      << ",\"transferred_bytes\":" << metrics.transferred_bytes
                      << ",\"transaction_efficiency\":" << metrics.transaction_efficiency << "}\n";
        } else if (command == "analyze-shared") {
            const auto metrics = warpforge::analyze_shared_memory_access(addresses, mask, options.banks);
            std::cout << "{\"analysis\":\"shared-memory\",\"active_lanes\":" << metrics.active_lanes
                      << ",\"unique_words\":" << metrics.unique_words
                      << ",\"banks_used\":" << metrics.banks_used
                      << ",\"max_conflict_degree\":" << metrics.max_conflict_degree
                      << ",\"total_bank_conflicts\":" << metrics.total_bank_conflicts << "}\n";
        } else if (command == "analyze-divergence") {
            std::vector<std::uint64_t> paths(options.lanes);
            for (std::size_t lane = 0; lane < options.lanes; ++lane) {
                paths[lane] = static_cast<std::uint64_t>(lane / options.stride);
            }
            const auto metrics = warpforge::analyze_warp_divergence(paths, mask);
            std::cout << "{\"analysis\":\"warp-divergence\",\"total_lanes\":" << metrics.total_lanes
                      << ",\"active_lanes\":" << metrics.active_lanes
                      << ",\"distinct_paths\":" << metrics.distinct_paths
                      << ",\"max_path_lanes\":" << metrics.max_path_lanes
                      << ",\"path_execution_efficiency\":" << metrics.path_execution_efficiency << "}\n";
        } else {
            print_usage();
            return 2;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "warpforge: " << error.what() << '\n';
        return 2;
    }
}
