#include "warpforge/shared_memory.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

int main() {
    std::array<std::uint64_t, 32> words{};
    std::array<bool, 32> active{};
    active.fill(true);

    for (std::size_t lane = 0; lane < 32; ++lane) words[lane] = lane;
    const auto conflict_free = warpforge::analyze_shared_memory_access(words, active);
    require(conflict_free.active_lanes == 32, "active lane count");
    require(conflict_free.unique_words == 32, "unique word count");
    require(conflict_free.banks_used == 32, "all banks used");
    require(conflict_free.max_conflict_degree == 1, "contiguous access is conflict-free");
    require(conflict_free.total_bank_conflicts == 0, "no conflicts for contiguous access");

    for (std::size_t lane = 0; lane < 32; ++lane) words[lane] = lane * 2;
    const auto two_way = warpforge::analyze_shared_memory_access(words, active);
    require(two_way.banks_used == 16, "stride two uses sixteen banks");
    require(two_way.max_conflict_degree == 2, "stride two creates two-way conflicts");
    require(two_way.total_bank_conflicts == 16, "stride two total conflicts");

    for (std::size_t lane = 0; lane < 32; ++lane) words[lane] = lane * 32;
    const auto thirty_two_way = warpforge::analyze_shared_memory_access(words, active);
    require(thirty_two_way.banks_used == 1, "stride 32 uses one bank");
    require(thirty_two_way.max_conflict_degree == 32, "stride 32 creates 32-way conflicts");
    require(thirty_two_way.total_bank_conflicts == 31, "stride 32 conflict count");

    words.fill(7);
    const auto broadcast = warpforge::analyze_shared_memory_access(words, active);
    require(broadcast.unique_words == 1, "broadcast has one unique word");
    require(broadcast.max_conflict_degree == 1, "broadcast is not a bank conflict");
    require(broadcast.total_bank_conflicts == 0, "broadcast creates no conflicts");

    active.fill(false);
    active[0] = true;
    active[1] = true;
    words[0] = 3;
    words[1] = 35;
    const auto partial = warpforge::analyze_shared_memory_access(words, active);
    require(partial.active_lanes == 2, "partial warp lane count");
    require(partial.max_conflict_degree == 2, "partial warp conflict degree");

    bool rejected = false;
    try {
        (void)warpforge::analyze_shared_memory_access(words, active, 0);
    } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "zero bank count rejected");

    std::cout << "shared memory tests passed\n";
}
