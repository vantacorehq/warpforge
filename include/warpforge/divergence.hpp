#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <stdexcept>

namespace warpforge {

struct DivergenceMetrics {
    std::size_t total_lanes{};
    std::size_t active_lanes{};
    std::size_t distinct_paths{};
    std::size_t max_path_lanes{};
    double path_execution_efficiency{};
};

// Models the lane utilization of a single warp-level branch instruction.
// Each distinct path is assumed to execute serially; this is a structural
// estimate, not a prediction of cycle count or compiler-generated control flow.
[[nodiscard]] inline DivergenceMetrics analyze_warp_divergence(
    std::span<const std::uint64_t> lane_paths,
    std::span<const bool> active_lanes) {
    if (lane_paths.size() != active_lanes.size()) {
        throw std::invalid_argument("lane path and activity arrays must have equal length");
    }

    DivergenceMetrics result{};
    result.total_lanes = lane_paths.size();
    std::map<std::uint64_t, std::size_t> path_counts;

    for (std::size_t lane = 0; lane < lane_paths.size(); ++lane) {
        if (!active_lanes[lane]) continue;
        ++result.active_lanes;
        ++path_counts[lane_paths[lane]];
    }

    result.distinct_paths = path_counts.size();
    for (const auto& [path, count] : path_counts) {
        (void)path;
        result.max_path_lanes = std::max(result.max_path_lanes, count);
    }

    if (result.total_lanes != 0 && result.distinct_paths != 0) {
        const auto serialized_slots =
            static_cast<double>(result.total_lanes) *
            static_cast<double>(result.distinct_paths);
        result.path_execution_efficiency =
            static_cast<double>(result.active_lanes) / serialized_slots;
    }
    return result;
}

} // namespace warpforge
