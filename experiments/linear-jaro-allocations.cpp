/* SPDX-License-Identifier: MIT */
// Separate executable: instrument allocations without disturbing timed benchmarks.
// Counts requested allocation bytes, not retained heap size or peak RSS.
#include <rapidfuzz/distance/Jaro.hpp>
#include <cstdlib>
#include <iostream>
#include <new>
#include <random>
#include <string>
#include <vector>

namespace {
struct Counts {
    size_t calls;
    size_t bytes;
};
Counts counts{0, 0};
bool track = false;

void begin_count()
{
    counts = {0, 0};
    track = true;
}

Counts end_count()
{
    track = false;
    return counts;
}

void* allocate(size_t size)
{
    if (track) {
        ++counts.calls;
        counts.bytes += size;
    }
    if (void* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}
} // namespace

void* operator new(size_t size) { return allocate(size); }
void* operator new[](size_t size) { return allocate(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
#if __cplusplus >= 201402L
void operator delete(void* p, size_t) noexcept { std::free(p); }
void operator delete[](void* p, size_t) noexcept { std::free(p); }
#endif

namespace rd = rapidfuzz::detail;
volatile double sink = 0;

template <typename CharT>
struct OldCache {
    std::vector<CharT> s1;
    rd::BlockPatternMatchVector bits;

    explicit OldCache(const std::basic_string<CharT>& a)
        : s1(a.begin(), a.end()), bits(rd::make_range(a)) {}

    double similarity(const std::basic_string<CharT>& b, double cutoff) const
    {
        return rd::jaro_similarity(bits, rd::make_range(s1), rd::make_range(b), cutoff);
    }
};

void print_row(const char* mode, const char* alphabet, size_t len, size_t target,
               double cutoff, Counts old, Counts updated)
{
    std::cout << mode << ',' << alphabet << ',' << len << ',' << target << ',' << cutoff
              << ',' << old.calls << ',' << updated.calls << ',' << old.bytes << ','
              << updated.bytes << '\n';
}

template <typename CharT>
void run(const char* label, uint32_t offset, size_t alphabet, std::mt19937& rng)
{
    for (size_t len : {size_t(64), size_t(65), size_t(128), size_t(256), size_t(512),
                       size_t(1000), size_t(10000)}) {
        std::basic_string<CharT> a;
        for (size_t i = 0; i < len; ++i)
            a.push_back(static_cast<CharT>(offset + rng() % alphabet));

        begin_count();
        const OldCache<CharT> baseline(a);
        const auto old_build = end_count();
        begin_count();
        const rapidfuzz::CachedJaro<CharT> indexed(a);
        const auto new_build = end_count();
        print_row("cached-build", label, len, 0, 0.0, old_build, new_build);

        for (size_t target : {len, std::max(size_t(1), len / 8), len * 4}) {
            std::basic_string<CharT> b;
            for (size_t i = 0; i < target; ++i)
                b.push_back(static_cast<CharT>(offset + rng() % alphabet));
            for (double cutoff : {0.0, 0.95}) {
                begin_count();
                sink = rd::jaro_similarity_impl<false>(rd::make_range(a), rd::make_range(b), cutoff);
                const auto old_static = end_count();
                begin_count();
                sink = rd::jaro_similarity_impl<true>(rd::make_range(a), rd::make_range(b), cutoff);
                const auto new_static = end_count();
                print_row("static", label, len, target, cutoff, old_static, new_static);

                begin_count();
                sink = baseline.similarity(b, cutoff);
                const auto old_cached = end_count();
                begin_count();
                sink = indexed.similarity(b, cutoff);
                const auto new_cached = end_count();
                print_row("cached-match", label, len, target, cutoff, old_cached, new_cached);
            }
        }
    }
}

int main()
{
    std::mt19937 rng(0x4a61726f);
    std::cout << "mode,alphabet,pattern_length,target_length,cutoff,old_allocations,new_allocations,"
                 "old_requested_bytes,new_requested_bytes\n";
    run<char>("ASCII-26", 65, 26, rng);
    run<char32_t>("Unicode-128", 0x400, 128, rng);
    run<char32_t>("Unicode-4096", 0x10000, 4096, rng);
}
