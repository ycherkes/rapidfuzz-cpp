/* SPDX-License-Identifier: MIT */
/*
 * Position-chain matching adapted from Raffinert.FuzzySharp (MIT).
 * Copyright (c) 2018
 * https://github.com/Raffinert/Raffinert.FuzzySharp/blob/master/FuzzySharp/Utils/JaroPositionIndex.cs
 */

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

#include "rapidfuzz/details/common.hpp"
#include "rapidfuzz/details/config.hpp"

namespace rapidfuzz {
namespace detail {

// Element types the index can key exactly like BlockPatternMatchVector.
template <typename CharT>
struct JaroPositionIndexSupported
    : std::integral_constant<bool, std::is_integral<CharT>::value && sizeof(CharT) <= sizeof(uint64_t)> {};

// Symbol identity of BlockPatternMatchVector: char is always taken as an
// unsigned byte; every other type compares as static_cast<uint64_t>, so 0-255
// share the direct table. Using the same keys keeps mixed-type comparisons
// (e.g. a byte pattern against UTF-32 text) identical to the bit-parallel path.
template <typename CharT>
static inline uint64_t jaro_symbol_key(CharT ch) noexcept
{
    return std::is_same<CharT, char>::value ? static_cast<uint64_t>(static_cast<unsigned char>(ch))
                                            : static_cast<uint64_t>(ch);
}

// Fibonacci hashing into a table of 2^(64 - shift) entries: spreads both dense
// code point ranges and keys that differ only in their high bits.
static inline size_t jaro_slot_hash(uint64_t key, unsigned shift) noexcept
{
    return opt_static_cast<size_t>((key * UINT64_C(0x9E3779B97F4A7C15)) >> shift);
}

template <typename CharT>
class JaroPositionIndex {
    // Compact position links halve the index footprint on 64-bit systems.
    // The caller falls back to the original algorithm if the pattern is too
    // large to represent; UINT32_MAX is reserved for the end of a chain.
    using Position = uint32_t;
    static Position missing() noexcept
    {
        return (std::numeric_limits<Position>::max)();
    }

    static constexpr size_t direct_slots = 256;

    // Open-addressing map from a key outside 0-255 to 1 + its index in
    // other_heads (0 marks an empty entry). It is sized from the pattern
    // length up front: growing a small map symbol by symbol dominated
    // construction for high-cardinality alphabets.
    class SymbolMap {
        struct Entry {
            uint64_t key;
            Position value;
        };
        std::unique_ptr<Entry[]> table;
        size_t mask = 0;
        size_t used = 0;
        unsigned shift = 64;

        void allocate(size_t capacity)
        {
            table.reset(new Entry[capacity]());
            mask = capacity - 1;
            shift = 64;
            for (size_t c = capacity; c > 1; c >>= 1)
                --shift;
        }

        void grow()
        {
            std::unique_ptr<Entry[]> old(table.release());
            const size_t old_capacity = mask + 1;
            allocate(2 * old_capacity);
            for (size_t j = 0; j < old_capacity; ++j) {
                if (!old[j].value) continue;
                size_t i = jaro_slot_hash(old[j].key, shift);
                while (table[i].value)
                    i = (i + 1) & mask;
                table[i] = old[j];
            }
        }

    public:
        void reserve(size_t expected)
        {
            size_t capacity = 16;
            while (capacity < 2 * expected)
                capacity <<= 1;
            allocate(capacity);
        }

        Position get(uint64_t key) const noexcept
        {
            if (!table) return 0;
            for (size_t i = jaro_slot_hash(key, shift);; i = (i + 1) & mask) {
                const Entry& e = table[i];
                if (!e.value || e.key == key) return e.value;
            }
        }

        // Returns the value of key, inserting new_value if key is absent.
        Position get_or_insert(uint64_t key, Position new_value)
        {
            if (!table) reserve(8);
            for (size_t i = jaro_slot_hash(key, shift);; i = (i + 1) & mask) {
                Entry& e = table[i];
                if (e.value && e.key != key) continue;
                if (e.value) return e.value;
                if (2 * (used + 1) > mask + 1) {
                    grow();
                    return get_or_insert(key, new_value);
                }
                e.key = key;
                e.value = new_value;
                ++used;
                return new_value;
            }
        }
    };

    // Per-symbol cursors: the 256 direct keys are kept inline, so a one-off
    // comparison keeps them on the stack without another allocation (moving
    // them to the heap measurably slowed byte matching with GCC); other keys
    // use a separate array in order of first occurrence.
    struct DenseCursors {
        Position* direct;
        Position* other;

        Position& get_direct(size_t id) noexcept
        {
            return direct[id];
        }
        Position& get_other(size_t index) noexcept
        {
            return other[index];
        }
    };

    // Cursors of the symbols a short text touches, initialized from the heads
    // on first use. Cheaper than copying every head when the text is much
    // shorter than the number of distinct pattern symbols.
    struct SparseCursors {
        struct Entry {
            Position slot_plus_one; // 0 marks an empty entry
            Position cursor;
        };
        Entry* table;
        size_t mask;
        unsigned shift;
        const Position* direct;
        const Position* other;

        Position& find(size_t slot, Position head) noexcept
        {
            const Position key = static_cast<Position>(slot + 1);
            for (size_t i = jaro_slot_hash(key, shift);; i = (i + 1) & mask) {
                Entry& e = table[i];
                if (e.slot_plus_one == key) return e.cursor;
                if (!e.slot_plus_one) {
                    e.slot_plus_one = key;
                    e.cursor = head;
                    return e.cursor;
                }
            }
        }

        Position& get_direct(size_t id) noexcept
        {
            return find(id, direct[id]);
        }
        Position& get_other(size_t index) noexcept
        {
            return find(direct_slots + index, other[index]);
        }
    };

    std::array<Position, direct_slots> direct_heads;
    std::vector<Position> other_heads;
    std::unique_ptr<Position[]> next;
    SymbolMap other_ids;

    template <typename Cursors, typename RangeT, typename Flags>
    void match_impl(Cursors cursors, size_t pattern_size, const RangeT& text, size_t bound,
                    Flags& flagged) const
    {
        // Locals keep the compiler from reloading the text length and the
        // vector pointers after each flag store: uint64_t stores may alias a
        // size_t length.
        const Position* const links = next.get();
        uint64_t* const P_flag = flagged.P_flag.data();
        uint64_t* const T_flag = flagged.T_flag.data();
        const size_t text_len = text.size();
        auto iter = text.begin();
        for (size_t j = 0; j < text_len; ++j, ++iter) {
            const uint64_t id = jaro_symbol_key(*iter);
            Position* cursor;
            if (id < direct_slots) {
                cursor = &cursors.get_direct(static_cast<size_t>(id));
            }
            else {
                const Position mapped = other_ids.get(id);
                if (!mapped) continue;
                cursor = &cursors.get_other(mapped - 1);
            }

            Position pos = *cursor;
            const size_t lo = j >= bound ? j - bound : 0;
            // Each link is visited at most once as the left window edge advances.
            while (pos != missing() && pos < lo)
                pos = links[pos];
            // A cached index may cover a suffix trimmed by jaro_bounds().
            // Test the upper edge without overflowing j + bound.
            if (pos != missing() && pos < pattern_size && (pos <= j || static_cast<size_t>(pos) - j <= bound)) {
                P_flag[pos / 64] |= uint64_t(1) << (pos % 64);
                T_flag[j / 64] |= uint64_t(1) << (j % 64);
                pos = links[pos];
            }
            *cursor = pos;
        }
    }

    using SparseEntry = typename SparseCursors::Entry;

    // Each cursor strategy has its own frame, so a call only reserves (and,
    // with stack-clash protection, probes) the stack buffer it uses.
    template <typename RangeT, typename Flags>
    RAPIDFUZZ_NOINLINE void match_sparse(size_t pattern_size, const RangeT& text, size_t bound,
                                         Flags& flagged) const
    {
        static constexpr size_t stack_entries = 128;
        size_t capacity = 4;
        unsigned bits = 2;
        while (capacity < 2 * text.size()) {
            capacity <<= 1;
            ++bits;
        }
        SparseEntry stack_table[stack_entries];
        std::unique_ptr<SparseEntry[]> heap_table;
        SparseEntry* table = stack_table;
        if (capacity > stack_entries) {
            heap_table.reset(new SparseEntry[capacity]);
            table = heap_table.get();
        }
        std::memset(static_cast<void*>(table), 0, capacity * sizeof(SparseEntry));
        match_impl(SparseCursors{table, capacity - 1, 64 - bits, direct_heads.data(), other_heads.data()},
                   pattern_size, text, bound, flagged);
    }

    // Very short texts (at most 8 elements, measured against the sparse
    // cursor table) no longer than the window bound never move the window's left
    // edge, so a symbol's matches always consume a prefix of its chain: its
    // cursor is the first position not yet flagged. No cursor state is
    // needed; the walk costs at most the earlier matches of the same symbol.
    template <typename RangeT, typename Flags>
    void match_short(size_t pattern_size, const RangeT& text, size_t bound, Flags& flagged) const
    {
        const Position* const links = next.get();
        uint64_t* const P_flag = flagged.P_flag.data();
        uint64_t* const T_flag = flagged.T_flag.data();
        const size_t text_len = text.size();
        auto iter = text.begin();
        for (size_t j = 0; j < text_len; ++j, ++iter) {
            const uint64_t id = jaro_symbol_key(*iter);
            Position pos;
            if (id < direct_slots) {
                pos = direct_heads[static_cast<size_t>(id)];
            }
            else {
                const Position mapped = other_ids.get(id);
                if (!mapped) continue;
                pos = other_heads[mapped - 1];
            }
            // Chains ascend and missing() exceeds any pattern size, so one
            // test also stops at the end of the (possibly trimmed) pattern.
            while (pos < pattern_size && (P_flag[pos / 64] >> (pos % 64)) & 1)
                pos = links[pos];
            if (pos < pattern_size && static_cast<size_t>(pos) <= j + bound) {
                P_flag[pos / 64] |= uint64_t(1) << (pos % 64);
                T_flag[j / 64] |= uint64_t(1) << (j % 64);
            }
        }
    }

    template <typename RangeT, typename Flags>
    RAPIDFUZZ_NOINLINE void match_dense(size_t pattern_size, const RangeT& text, size_t bound,
                                        Flags& flagged) const
    {
        static constexpr size_t stack_other = 768;
        std::array<Position, direct_slots> direct = direct_heads;
        Position stack_cursors[stack_other];
        std::unique_ptr<Position[]> heap_cursors;
        Position* other = stack_cursors;
        if (other_heads.size() > stack_other) {
            heap_cursors.reset(new Position[other_heads.size()]);
            other = heap_cursors.get();
        }
        if (!other_heads.empty())
            std::memcpy(other, other_heads.data(), other_heads.size() * sizeof(Position));
        match_impl(DenseCursors{direct.data(), other}, pattern_size, text, bound, flagged);
    }

public:
    // Every entry of next is assigned exactly once below. Avoid
    // zero-initializing it before the reverse pass.
    // A cached index is kept, so it releases the unused cursor reservation.
    template <typename RangeP>
    explicit JaroPositionIndex(const RangeP& pattern, bool compact = false)
        : next(new Position[pattern.size()])
    {
        direct_heads.fill(missing());
        if (sizeof(CharT) > 1) {
            // One cursor per distinct symbol at most: reserve once instead of
            // growing per symbol. Expect up to 1024 distinct wide symbols in
            // the map; more grow it.
            other_heads.reserve(pattern.size());
            other_ids.reserve((std::min)(pattern.size(), size_t(1024)));
        }
        Position* const links = next.get();
        for (size_t i = pattern.size(); i != 0;) {
            --i;
            const uint64_t id = jaro_symbol_key(pattern[i]);
            Position* head;
            if (id < direct_slots) {
                head = &direct_heads[static_cast<size_t>(id)];
            }
            else {
                const Position mapped = other_ids.get_or_insert(id, static_cast<Position>(other_heads.size() + 1));
                if (mapped > other_heads.size()) other_heads.push_back(missing());
                head = &other_heads[mapped - 1];
            }
            links[i] = *head;
            *head = static_cast<Position>(i);
        }
        if (compact) other_heads.shrink_to_fit();
    }

    // A one-off comparison owns and consumes the cursors.
    template <typename RangeT, typename Flags>
    void match_once(size_t pattern_size, const RangeT& text, size_t bound, Flags& flagged)
    {
        match_impl(DenseCursors{direct_heads.data(), other_heads.data()}, pattern_size, text, bound, flagged);
    }

    // Reusable index: each comparison works on private cursors, which keeps
    // the index immutable and safe to share between threads. A text much
    // shorter than the cursor arrays only materializes the cursors it uses;
    // otherwise the cursors are copied (to the stack when small).
    template <typename RangeT, typename Flags>
    void match(size_t pattern_size, const RangeT& text, size_t bound, Flags& flagged) const
    {
        const size_t cursor_count = direct_slots + other_heads.size();
        if (text.size() <= 8 && text.size() <= bound)
            match_short(pattern_size, text, bound, flagged);
        // A sparse table beyond the stack is only worthwhile when the cursor
        // copy would need the heap as well.
        else if (4 * text.size() < cursor_count && (text.size() <= 64 || cursor_count > 1024))
            match_sparse(pattern_size, text, bound, flagged);
        else
            match_dense(pattern_size, text, bound, flagged);
    }
};

} // namespace detail
} // namespace rapidfuzz
