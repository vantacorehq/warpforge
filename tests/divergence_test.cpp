#include "warpforge/divergence.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void require_near(double actual, double expected, const char* message) {
    require(std::abs(actual - expected) < 1e-12, message);
}

int main() {
    std::array<std::uint64_t, 32> paths{};
    std::array<bool, 32> active{};
    active.fill(true);

    const auto uniform = warpforge::analyze_warp_divergence(paths, active);
    require(uniform.total_lanes == 32, "warp width");
    require(uniform.active_lanes == 32, "uniform active lanes");
    require(uniform.distinct_paths == 1, "uniform path count");
    require(uniform.max_path_lanes == 32, "uniform path occupancy");
    require_near(uniform.path_execution_efficiency, 1.0, "uniform efficiency");

    for (std::size_t lane = 0; lane < 32; ++lane) paths[lane] = lane / 16;
    const auto two_way = warpforge::analyze_warp_divergence(paths, active);
    require(two_way.distinct_paths == 2, "two-way path count");
    require(two_way.max_path_lanes == 16, "two-way maximum path occupancy");
    require_near(two_way.path_execution_efficiency, 0.5, "two-way efficiency");

    for (std::size_t lane = 0; lane < 32; ++lane) paths[lane] = lane;
    const auto all_distinct = warpforge::analyze_warp_divergence(paths, active);
    require(all_distinct.distinct_paths == 32, "all-distinct path count");
    require(all_distinct.max_path_lanes == 1, "all-distinct occupancy");
    require_near(all_distinct.path_execution_efficiency, 1.0 / 32.0, "all-distinct efficiency");

    active.fill(false);
    active[0] = true;
    active[1] = true;
    paths[0] = 7;
    paths[1] = 7;
    const auto partial = warpforge::analyze_warp_divergence(paths, active);
    require(partial.active_lanes == 2, "partial active lanes");
    require(partial.distinct_paths == 1, "partial path count");
    require_near(partial.path_execution_efficiency, 2.0 / 32.0, "partial warp efficiency");

    active.fill(false);
    const auto empty = warpforge::analyze_warp_divergence(paths, active);
    require(empty.active_lanes == 0, "empty active mask");
    require(empty.distinct_paths == 0, "empty path count");
    require_near(empty.path_execution_efficiency, 0.0, "empty efficiency");

    bool rejected = false;
    try {
        (void)warpforge::analyze_warp_divergence(
            std::span<const std::uint64_t>(paths.data(), 2),
            std::span<const bool>(active.data(), 1));
    } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "mismatched lane arrays rejected");

    std::cout << "divergence tests passed\n";
}
