/* SPDX-License-Identifier: MIT */
/*
 * Position-chain matching adapted from Raffinert.FuzzySharp (MIT).
 * Copyright (c) 2018
 * https://github.com/Raffinert/Raffinert.FuzzySharp/blob/master/FuzzySharp/Utils/JaroPositionIndex.cs
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#include "rapidfuzz/details/GrowingHashmap.hpp"
#include <vector>

namespace rapidfuzz {
namespace detail {

// Same-type integral sequences only. Mixed signed/unsigned comparisons must
// retain the original scorer's semantics, rather than narrowing either input.
template <typename CharT>
class JaroPositionIndex {
    // Compact position links halve the index footprint on 64-bit systems.
    // The caller falls back to the original algorithm if the pattern is too
    // large to represent; UINT32_MAX is reserved for the end of a chain.
    using Position = uint32_t;
    static Position missing() noexcept { return (std::numeric_limits<Position>::max)(); }

    static uint64_t symbol(CharT ch) noexcept
    {
        // Include all 256 values of a signed or unsigned byte in the direct table.
        return sizeof(CharT) == 1 ? static_cast<unsigned char>(ch) : static_cast<uint64_t>(ch);
    }

    std::array<Position, 256> heads;
    std::unique_ptr<Position[]> next;
    GrowingHashmap<uint64_t, Position> other_ids;
    std::vector<Position> other_heads;

    Position& get_or_add(CharT ch)
    {
        const uint64_t id = symbol(ch);
        if (id < heads.size()) return heads[static_cast<size_t>(id)];
        // Zero is the empty-slot sentinel in GrowingHashmap.
        Position& mapped = other_ids[id];
        if (!mapped) {
            other_heads.push_back(missing());
            mapped = static_cast<Position>(other_heads.size());
        }
        return other_heads[mapped - 1];
    }

    template <typename RangeT, typename Flags>
    void match_impl(std::array<Position, 256>& cursors, std::vector<Position>& other_cursors,
                    size_t pattern_size, const RangeT& text, size_t bound, Flags& flagged) const
    {
        auto iter = text.begin();
        for (size_t j = 0; j < text.size(); ++j, ++iter) {
            const CharT ch = static_cast<CharT>(*iter);
            const uint64_t id = symbol(ch);
            Position* cursor;
            if (id < cursors.size()) {
                cursor = &cursors[static_cast<size_t>(id)];
            }
            else {
                const Position mapped = other_ids.get(id);
                if (!mapped) continue;
                cursor = &other_cursors[mapped - 1];
            }

            Position pos = *cursor;
            const size_t lo = j >= bound ? j - bound : 0;
            // Each link is visited at most once as the left window edge advances.
            while (pos != missing() && pos < lo) pos = next[pos];
            // A cached index may cover a suffix trimmed by jaro_bounds().
            // Test the upper edge without overflowing j + bound.
            if (pos != missing() && pos < pattern_size && (pos <= j || static_cast<size_t>(pos) - j <= bound)) {
                flagged.P_flag[pos / 64] |= uint64_t(1) << (pos % 64);
                flagged.T_flag[j / 64] |= uint64_t(1) << (j % 64);
                pos = next[pos];
            }
            *cursor = pos;
        }
    }

public:
    template <typename RangeP>
    // Every entry is assigned exactly once below. Avoid zero-initializing it
    // before the reverse pass.
    explicit JaroPositionIndex(const RangeP& pattern) : next(new Position[pattern.size()])
    {
        heads.fill(missing());
        for (size_t i = pattern.size(); i != 0;) {
            --i;
            Position& head = get_or_add(static_cast<CharT>(pattern[i]));
            next[i] = head;
            head = static_cast<Position>(i);
        }
    }

    // A one-off comparison owns and consumes the cursors.
    template <typename RangeT, typename Flags>
    void match_once(size_t pattern_size, const RangeT& text, size_t bound, Flags& flagged)
    {
        match_impl(heads, other_heads, pattern_size, text, bound, flagged);
    }

    // Reusable index; private cursor copies
    // keep the index immutable and safe to share between threads.
    template <typename RangeT, typename Flags>
    void match(size_t pattern_size, const RangeT& text, size_t bound, Flags& flagged) const
    {
        auto cursors = heads;
        auto other_cursors = other_heads;
        match_impl(cursors, other_cursors, pattern_size, text, bound, flagged);
    }
};

} // namespace detail
} // namespace rapidfuzz
