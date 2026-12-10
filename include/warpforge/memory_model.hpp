#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace warpforge {

struct WarpAccessMetrics {
    std::size_t active_lanes{};
    std::size_t requested_bytes{};
    std::size_t unique_requested_bytes{};
    std::size_t sectors_touched{};
    std::size_t transferred_bytes{};
    double transaction_efficiency{};
};

// Models fixed-size memory sectors touched by active lane accesses.
// Addresses are byte addresses; each active lane performs one access_width-byte access.
[[nodiscard]] inline WarpAccessMetrics analyze_warp_access(
    std::span<const std::uint64_t> lane_addresses,
    std::span<const bool> active_lanes,
    std::size_t access_width,
    std::size_t sector_bytes = 32) {
    if (lane_addresses.size() != active_lanes.size()) {
        throw std::invalid_argument("lane address and activity arrays must have equal length");
    }
    if (access_width == 0 || sector_bytes == 0) {
        throw std::invalid_argument("access width and sector size must be non-zero");
    }

    WarpAccessMetrics result{};
    std::vector<std::pair<std::uint64_t, std::uint64_t>> byte_ranges;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> sector_ranges;
    byte_ranges.reserve(lane_addresses.size());
    sector_ranges.reserve(lane_addresses.size());

    for (std::size_t lane = 0; lane < lane_addresses.size(); ++lane) {
        if (!active_lanes[lane]) continue;
        ++result.active_lanes;
        if (result.requested_bytes > std::numeric_limits<std::size_t>::max() - access_width) {
            throw std::overflow_error("requested byte count overflow");
        }
        result.requested_bytes += access_width;

        const auto address = lane_addresses[lane];
        const auto width_minus_one = static_cast<std::uint64_t>(access_width - 1);
        if (width_minus_one > std::numeric_limits<std::uint64_t>::max() - address) {
            throw std::overflow_error("lane address range overflow");
        }
        const auto last_byte = address + width_minus_one;
        byte_ranges.emplace_back(address, last_byte);
        sector_ranges.emplace_back(address / sector_bytes, last_byte / sector_bytes);
    }

    std::sort(byte_ranges.begin(), byte_ranges.end());
    bool have_bytes = false;
    std::uint64_t byte_start = 0;
    std::uint64_t byte_end = 0;
    std::uint64_t unique_bytes = 0;
    for (const auto& [start, end] : byte_ranges) {
        if (!have_bytes) {
            byte_start = start;
            byte_end = end;
            have_bytes = true;
            continue;
        }
        if (start <= byte_end || (byte_end != std::numeric_limits<std::uint64_t>::max() && start == byte_end + 1)) {
            byte_end = std::max(byte_end, end);
            continue;
        }
        const auto span = byte_end - byte_start;
        if (span == std::numeric_limits<std::uint64_t>::max() ||
            unique_bytes > std::numeric_limits<std::uint64_t>::max() - (span + 1)) {
            throw std::overflow_error("unique requested byte count overflow");
        }
        unique_bytes += span + 1;
        byte_start = start;
        byte_end = end;
    }
    if (have_bytes) {
        const auto span = byte_end - byte_start;
        if (span == std::numeric_limits<std::uint64_t>::max() ||
            unique_bytes > std::numeric_limits<std::uint64_t>::max() - (span + 1)) {
            throw std::overflow_error("unique requested byte count overflow");
        }
        unique_bytes += span + 1;
    }
    if (unique_bytes > std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("unique requested byte count exceeds platform size");
    }
    result.unique_requested_bytes = static_cast<std::size_t>(unique_bytes);

    std::sort(sector_ranges.begin(), sector_ranges.end());
    std::uint64_t sector_count = 0;
    bool have_range = false;
    std::uint64_t range_start = 0;
    std::uint64_t range_end = 0;
    for (const auto& [start, end] : sector_ranges) {
        if (!have_range) {
            range_start = start;
            range_end = end;
            have_range = true;
            continue;
        }
        if (start <= range_end || (range_end != std::numeric_limits<std::uint64_t>::max() && start == range_end + 1)) {
            range_end = std::max(range_end, end);
            continue;
        }
        const auto span = range_end - range_start;
        if (span == std::numeric_limits<std::uint64_t>::max() ||
            sector_count > std::numeric_limits<std::uint64_t>::max() - (span + 1)) {
            throw std::overflow_error("sector count overflow");
        }
        sector_count += span + 1;
        range_start = start;
        range_end = end;
    }
    if (have_range) {
        const auto span = range_end - range_start;
        if (span == std::numeric_limits<std::uint64_t>::max() ||
            sector_count > std::numeric_limits<std::uint64_t>::max() - (span + 1)) {
            throw std::overflow_error("sector count overflow");
        }
        sector_count += span + 1;
    }
    if (sector_count > std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("sector count exceeds platform size");
    }
    result.sectors_touched = static_cast<std::size_t>(sector_count);
    if (result.sectors_touched > std::numeric_limits<std::size_t>::max() / sector_bytes) {
        throw std::overflow_error("transferred byte count overflow");
    }
    result.transferred_bytes = result.sectors_touched * sector_bytes;
    if (result.transferred_bytes != 0) {
        result.transaction_efficiency =
            static_cast<double>(result.unique_requested_bytes) / static_cast<double>(result.transferred_bytes);
    }
    return result;
}

} // namespace warpforge
