#include "warpforge/memory_model.hpp"

#include <charconv>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::size_t parse_size(std::string_view text, const char* name) {
    std::size_t value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || value == 0) {
        throw std::invalid_argument(std::string("invalid ") + name + ": " + std::string(text));
    }
    return value;
}

void usage() {
    std::cerr << "Usage: warpforge analyze --lanes N --width BYTES --stride BYTES [--sector BYTES]\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2 || std::string_view(argv[1]) != "analyze") {
            usage();
            return 2;
        }

        std::size_t lanes = 32;
        std::size_t width = 4;
        std::size_t stride = 4;
        std::size_t sector = 32;
        for (int i = 2; i < argc; ++i) {
            const std::string_view key(argv[i]);
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + std::string(key));
            const std::string_view value(argv[++i]);
            if (key == "--lanes") lanes = parse_size(value, "lane count");
            else if (key == "--width") width = parse_size(value, "access width");
            else if (key == "--stride") stride = parse_size(value, "stride");
            else if (key == "--sector") sector = parse_size(value, "sector size");
            else throw std::invalid_argument("unknown option: " + std::string(key));
        }
        if (lanes > 1024) throw std::invalid_argument("lane count must not exceed 1024");
        if (lanes > static_cast<std::size_t>(-1) / stride) throw std::overflow_error("address generation overflow");

        std::vector<std::uint64_t> addresses(lanes);
        // Use a real bool array: vector<bool> is bit-packed and cannot form span<const bool>.
        std::unique_ptr<bool[]> active(new bool[lanes]);
        for (std::size_t lane = 0; lane < lanes; ++lane) {
            addresses[lane] = static_cast<std::uint64_t>(lane * stride);
            active[lane] = true;
        }
        const auto metrics = warpforge::analyze_warp_access(
            addresses, std::span<const bool>(active.get(), lanes), width, sector);

        std::cout << "{\"active_lanes\":" << metrics.active_lanes
                  << ",\"requested_bytes\":" << metrics.requested_bytes
                  << ",\"unique_requested_bytes\":" << metrics.unique_requested_bytes
                  << ",\"sectors_touched\":" << metrics.sectors_touched
                  << ",\"transferred_bytes\":" << metrics.transferred_bytes
                  << ",\"transaction_efficiency\":" << metrics.transaction_efficiency << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "warpforge: " << error.what() << '\n';
        return 2;
    }
}
