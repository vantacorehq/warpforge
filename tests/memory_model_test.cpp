#include "warpforge/memory_model.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <set>
#include <vector>
#include <stdexcept>

using warpforge::analyze_warp_access;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

int main() {
    std::array<std::uint64_t, 32> contiguous{};
    std::array<bool, 32> active{};
    for (std::size_t lane = 0; lane < 32; ++lane) {
        contiguous[lane] = lane * 4;
        active[lane] = true;
    }
    const auto coalesced = analyze_warp_access(contiguous, active, 4, 32);
    require(coalesced.active_lanes == 32, "coalesced active lane count");
    require(coalesced.requested_bytes == 128, "coalesced requested bytes");
    require(coalesced.unique_requested_bytes == 128, "coalesced unique bytes");
    require(coalesced.sectors_touched == 4, "coalesced sector count");
    require(coalesced.transferred_bytes == 128, "coalesced transferred bytes");
    require(std::abs(coalesced.transaction_efficiency - 1.0) < 1e-12, "coalesced efficiency");

    for (std::size_t lane = 0; lane < 32; ++lane) contiguous[lane] = lane * 32;
    const auto strided = analyze_warp_access(contiguous, active, 4, 32);
    require(strided.unique_requested_bytes == 128, "strided unique bytes");
    require(strided.sectors_touched == 32, "strided sector count");
    require(strided.transferred_bytes == 1024, "strided transferred bytes");
    require(std::abs(strided.transaction_efficiency - 0.125) < 1e-12, "strided efficiency");

    active.fill(false);
    active[0] = true;
    active[7] = true;
    contiguous[0] = 30;
    contiguous[7] = 64;
    const auto partial = analyze_warp_access(contiguous, active, 4, 32);
    require(partial.active_lanes == 2, "partial active lane count");
    require(partial.requested_bytes == 8, "partial requested bytes");
    require(partial.sectors_touched == 3, "cross-sector access accounting");
    require(partial.transferred_bytes == 96, "partial transferred bytes");

    std::array<std::uint64_t, 32> broadcast_addresses{};
    std::array<bool, 32> broadcast_active{};
    broadcast_active.fill(true);
    const auto broadcast = analyze_warp_access(broadcast_addresses, broadcast_active, 4, 32);
    require(broadcast.requested_bytes == 128, "broadcast requested bytes");
    require(broadcast.unique_requested_bytes == 4, "broadcast unique bytes");
    require(broadcast.sectors_touched == 1, "broadcast sector count");
    require(std::abs(broadcast.transaction_efficiency - 0.125) < 1e-12, "broadcast sector utilization");

    bool rejected = false;
    try {
        (void)analyze_warp_access(contiguous, active, 0, 32);
    } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "zero access width must be rejected");

    rejected = false;
    std::array<bool, 1> one_active{true};
    std::array<std::uint64_t, 1> near_max{UINT64_MAX - 1};
    try {
        (void)analyze_warp_access(near_max, one_active, 4, 32);
    } catch (const std::overflow_error&) { rejected = true; }
    require(rejected, "overflowing lane range must be rejected");

    std::array<std::uint64_t, 2> overlapping{30, 32};
    std::array<bool, 2> both_active{true, true};
    const auto overlap = analyze_warp_access(overlapping, both_active, 4, 32);
    require(overlap.requested_bytes == 8, "overlapping lanes retain requested byte count");
    require(overlap.unique_requested_bytes == 6, "overlapping accesses count each byte once");
    require(overlap.sectors_touched == 2, "overlapping unaligned accesses touch two sectors");

    std::array<bool, 2> no_active_lanes{false, false};
    const auto empty = analyze_warp_access(overlapping, no_active_lanes, 4, 32);
    require(empty.active_lanes == 0, "empty mask has no active lanes");
    require(empty.sectors_touched == 0, "empty mask touches no sectors");
    require(empty.transaction_efficiency == 0.0, "empty mask has zero efficiency");

    rejected = false;
    std::array<bool, 1> mismatched_mask{true};
    try {
        (void)analyze_warp_access(overlapping, mismatched_mask, 4, 32);
    } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "mismatched lane arrays must be rejected");


    // Deterministic property checks against a byte-by-byte reference model.
    std::uint64_t random_state = 0x9e3779b97f4a7c15ULL;
    const auto next_random = [&random_state]() mutable {
        random_state = random_state * 6364136223846793005ULL + 1442695040888963407ULL;
        return random_state;
    };
    for (std::size_t trial = 0; trial < 2'000; ++trial) {
        const std::size_t lanes = static_cast<std::size_t>(next_random() % 16) + 1;
        const std::size_t width = static_cast<std::size_t>(next_random() % 8) + 1;
        const std::size_t sector = static_cast<std::size_t>(next_random() % 64) + 1;
        std::array<std::uint64_t, 16> addresses{};
        std::array<bool, 16> mask{};
        std::set<std::uint64_t> reference_bytes;
        std::set<std::uint64_t> reference_sectors;
        std::size_t requested = 0;
        for (std::size_t lane = 0; lane < lanes; ++lane) {
            addresses[lane] = next_random() % 512;
            mask[lane] = (next_random() & 3U) != 0;
            if (!mask[lane]) continue;
            requested += width;
            for (std::size_t byte = 0; byte < width; ++byte) {
                const auto address = addresses[lane] + byte;
                reference_bytes.insert(address);
                reference_sectors.insert(address / sector);
            }
        }
        const auto actual = analyze_warp_access(
            std::span<const std::uint64_t>(addresses.data(), lanes),
            std::span<const bool>(mask.data(), lanes), width, sector);
        require(actual.requested_bytes == requested, "property requested bytes");
        require(actual.unique_requested_bytes == reference_bytes.size(), "property unique bytes");
        require(actual.sectors_touched == reference_sectors.size(), "property sector count");
        require(actual.transferred_bytes == reference_sectors.size() * sector, "property transferred bytes");
    }

    std::cout << "memory model tests passed\\n";
}
