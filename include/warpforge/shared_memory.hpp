#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace warpforge {

struct SharedMemoryMetrics {
    std::size_t active_lanes{};
    std::size_t unique_words{};
    std::size_t banks_used{};
    std::size_t max_conflict_degree{};
    std::size_t total_bank_conflicts{};
};

// Models one warp instruction where each active lane accesses one 32-bit word.
// Equal word addresses are broadcasts and do not create bank conflicts.
[[nodiscard]] inline SharedMemoryMetrics analyze_shared_memory_access(
    std::span<const std::uint64_t> lane_word_indices,
    std::span<const bool> active_lanes,
    std::size_t bank_count = 32) {
    if (lane_word_indices.size() != active_lanes.size()) {
        throw std::invalid_argument("lane address and activity arrays must have equal length");
    }
    if (bank_count == 0) {
        throw std::invalid_argument("bank count must be non-zero");
    }

    SharedMemoryMetrics result{};
    std::vector<std::pair<std::size_t, std::uint64_t>> accesses;
    accesses.reserve(lane_word_indices.size());

    for (std::size_t lane = 0; lane < lane_word_indices.size(); ++lane) {
        if (!active_lanes[lane]) continue;
        ++result.active_lanes;
        const auto word = lane_word_indices[lane];
        accesses.emplace_back(static_cast<std::size_t>(word % bank_count), word);
    }

    std::sort(accesses.begin(), accesses.end());
    bool have_bank = false;
    std::size_t current_bank = 0;
    std::size_t words_in_bank = 0;
    std::uint64_t previous_word = 0;

    const auto finish_bank = [&]() {
        if (words_in_bank == 0) return;
        ++result.banks_used;
        result.max_conflict_degree = std::max(result.max_conflict_degree, words_in_bank);
        result.total_bank_conflicts += words_in_bank - 1;
    };

    for (const auto& [bank, word] : accesses) {
        if (!have_bank || bank != current_bank) {
            finish_bank();
            have_bank = true;
            current_bank = bank;
            words_in_bank = 1;
            previous_word = word;
            ++result.unique_words;
        } else if (word != previous_word) {
            ++words_in_bank;
            previous_word = word;
            ++result.unique_words;
        }
    }
    finish_bank();
    return result;
}

} // namespace warpforge
