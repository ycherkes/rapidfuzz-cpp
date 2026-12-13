/* SPDX-License-Identifier: MIT */
// Differential validation and native A/B benchmark against the unmodified
// multiword path. Run with -O3 -DNDEBUG -std=c++11 (no fast-math).
#include <rapidfuzz/distance/Jaro.hpp>
#include <rapidfuzz/distance/JaroWinkler.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>
#include <thread>
#include <atomic>

namespace rd = rapidfuzz::detail;

template <bool Indexed, typename S1, typename S2>
double score(const S1& a, const S2& b, double cutoff = 0.0)
{
    return rd::jaro_similarity_impl<Indexed>(rd::make_range(a), rd::make_range(b), cutoff);
}

template <typename S1, typename S2>
double baseline_winkler(const S1& a, const S2& b)
{
    double sim = score<false>(a, b);
    size_t prefix = 0;
    const size_t max_prefix = std::min(size_t(4), std::min(a.size(), b.size()));
    while (prefix < max_prefix && a[prefix] == b[prefix]) ++prefix;
    if (sim > 0.7) {
        double prefix_sim = static_cast<double>(prefix) * 0.1;
        double bonus = prefix_sim * (1.0 - sim);
        sim += bonus;
        sim = std::min(sim, 1.0);
    }
    return sim;
}

static size_t comparisons = 0;
template <typename S1, typename S2>
void check(const S1& a, const S2& b)
{
    const double expected = score<false>(a, b);
    const double expected_winkler = baseline_winkler(a, b);
    using CharT = typename S1::value_type;
    const rd::BlockPatternMatchVector baseline_cache(rd::make_range(a));
    const rapidfuzz::CachedJaro<CharT> cached(a);
    const rapidfuzz::CachedJaroWinkler<CharT> cached_winkler(a);
    // Compare exact output, including cutoff boundaries. Don't hide mismatches
    // in an aggregate sum or a tolerance.
    const double cutoffs[] = {0.0, 0.5, 0.8, 0.95, 1.0, expected,
        std::nextafter(expected, 1.0), std::nextafter(expected, 0.0)};
    for (double cutoff : cutoffs) {
        const double ref = score<false>(a, b, cutoff);
        const double actual = rapidfuzz::jaro_similarity(a, b, cutoff);
        if (ref != actual) {
            std::cerr << "Jaro mismatch: lengths " << a.size() << "," << b.size()
                      << " cutoff " << std::setprecision(17) << cutoff
                      << " expected " << ref << " actual " << actual << "\n";
            std::exit(1);
        }
        const double ref_w = expected_winkler >= cutoff ? expected_winkler : 0.0;
        const double actual_w = rapidfuzz::jaro_winkler_similarity(a, b, 0.1, cutoff);
        if (ref_w != actual_w) {
            std::cerr << "Winkler mismatch: " << std::setprecision(17)
                      << ref_w << " vs " << actual_w << "\n";
            std::exit(1);
        }
        const double cached_ref = rd::jaro_similarity(baseline_cache, rd::make_range(a),
                                                      rd::make_range(b), cutoff);
        const double cached_w_ref = rd::jaro_winkler_similarity(baseline_cache, rd::make_range(a),
                                                                rd::make_range(b), 0.1, cutoff);
        if (cached_ref != cached.similarity(b, cutoff) ||
            cached_w_ref != cached_winkler.similarity(b, cutoff)) {
            std::cerr << "Cached mismatch: " << a.size() << "," << b.size()
                      << " cutoff " << std::setprecision(17) << cutoff << "\n";
            std::exit(1);
        }
        if (ref != rd::jaro_similarity_impl<true>(rd::make_range(a), rd::make_range(b), cutoff, 65)) {
            std::cerr << "Forced position-index mismatch\n";
            std::exit(1);
        }
        comparisons += 5;
    }
}

template <typename CharT>
std::basic_string<CharT> random_string(size_t len, size_t alphabet, std::mt19937& rng,
                                     uint32_t offset = 0)
{
    std::basic_string<CharT> result;
    result.reserve(len);
    for (size_t i = 0; i < len; ++i)
        result.push_back(static_cast<CharT>(offset + rng() % alphabet));
    return result;
}

template <typename CharT>
void correctness(std::mt19937& rng, uint32_t offset)
{
    const size_t lengths[] = {0,1,2,16,31,32,63,64,65,66,95,127,128,129,255,256,257,511,512,1024};
    for (size_t len : lengths) {
        for (size_t alphabet : {size_t(1), size_t(2), size_t(4), size_t(26), size_t(128)}) {
            for (int i = 0; i < 16; ++i) {
                const auto a = random_string<CharT>(len, alphabet, rng, offset);
                const size_t n = (i % 3 == 0) ? len / 2 : (i % 3 == 1) ? len : len + 17;
                auto b = random_string<CharT>(n, alphabet, rng, offset);
                check(a, b);
                check(b, a);
                b = a;
                if (!b.empty()) {
                    b[rng() % b.size()] = static_cast<CharT>(offset + rng() % alphabet);
                    const size_t pos = rng() % b.size();
                    if (pos + 1 < b.size()) std::swap(b[pos], b[pos + 1]);
                }
                check(a, b);
                check(b, a);
            }
        }
    }
}


// Mixed element types: keys must follow BlockPatternMatchVector exactly
// (char as unsigned byte, other types as uint64_t), while transpositions use
// the C++ comparison. Values straddle 0, 127/128, 255/256 and wrap-around.
template <typename T>
std::vector<T> from_pool(const std::vector<int64_t>& pool, size_t len, std::mt19937& rng)
{
    std::vector<T> result;
    result.reserve(len);
    for (size_t i = 0; i < len; ++i) result.push_back(static_cast<T>(pool[rng() % pool.size()]));
    return result;
}

template <typename A, typename B>
void mixed_pair(const std::vector<int64_t>& pool, std::mt19937& rng)
{
    for (size_t p : {size_t(1), size_t(63), size_t(65), size_t(129), size_t(130), size_t(200), size_t(513), size_t(1100)})
        for (size_t t : {size_t(1), size_t(2), size_t(17), size_t(64), size_t(65), size_t(130), size_t(600), size_t(2300)}) {
            const auto a = from_pool<A>(pool, p, rng);
            auto b = from_pool<B>(pool, t, rng);
            check(a, b);
            check(b, a);
            // Shared content: copy a converted, then perturb.
            std::vector<B> c(a.begin(), a.end());
            if (!c.empty()) c[rng() % c.size()] = static_cast<B>(pool[rng() % pool.size()]);
            check(a, c);
            check(c, a);
        }
}

void mixed_correctness(std::mt19937& rng)
{
    const std::vector<int64_t> pool = {0, 1, 65, 97, 127, 128, 200, 255, 256, 257, 1000, 0x400, 0xFFFF,
        0x10000, -1, -2, -128, -129, -256, 0x7FFFFFFF, int64_t(0xFFFFFFFF), int64_t(0x100000000)};
    const std::vector<int64_t> narrow = {0, 65, 66, 127, 128, 200, 255, -1, -128};
    mixed_pair<char, char32_t>(pool, rng);
    mixed_pair<char, unsigned char>(narrow, rng);
    mixed_pair<signed char, unsigned char>(narrow, rng);
    mixed_pair<signed char, char32_t>(pool, rng);
    mixed_pair<signed char, signed char>(narrow, rng);
    mixed_pair<uint8_t, uint32_t>(pool, rng);
    mixed_pair<uint8_t, uint16_t>(pool, rng);
    mixed_pair<uint16_t, uint32_t>(pool, rng);
    mixed_pair<int16_t, char32_t>(pool, rng);
    mixed_pair<int16_t, uint64_t>(pool, rng);
    mixed_pair<int64_t, uint64_t>(pool, rng);
    mixed_pair<int32_t, wchar_t>(pool, rng);
}

template <bool Indexed, typename CharT>
double measure(const std::vector<std::basic_string<CharT>>& a,
               const std::vector<std::basic_string<CharT>>& b,
               double cutoff, size_t reps, volatile double& sink,
               size_t wide_threshold = rd::jaro_position_index_threshold)
{
    const auto start = std::chrono::steady_clock::now();
    double sum = 0;
    for (size_t k = 0; k < reps; ++k)
        for (size_t i = 0; i < a.size(); ++i)
            sum += rd::jaro_similarity_impl<Indexed>(rd::make_range(a[i]), rd::make_range(b[i]), cutoff, wide_threshold);
    sink = sink + sum;
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count()
        / static_cast<double>(reps * a.size());
}

template <typename CharT>
void benchmark(const char* label, std::mt19937& rng, uint32_t offset, size_t alphabet)
{
    volatile double sink = 0;
    for (size_t len : {size_t(64),size_t(65),size_t(128),size_t(256),size_t(512),size_t(1000),size_t(10000)}) {
        for (int near = 0; near <= 1; ++near) {
            std::vector<std::basic_string<CharT>> a, b;
            for (size_t i = 0; i < 24; ++i) {
                a.push_back(random_string<CharT>(len, alphabet, rng, offset));
                auto candidate = near ? a.back() : random_string<CharT>(len, alphabet, rng, offset);
                if (near)
                    for (size_t k = 0; k < std::max(size_t(1), len / 50); ++k)
                        candidate[rng() % len] = static_cast<CharT>(offset + rng() % alphabet);
                b.push_back(candidate);
                check(a.back(), b.back());
            }
            for (double cutoff : {0.0, 0.95}) {
                // Warm up and alternate the order to reduce systematic bias.
                size_t reps = std::max(size_t(1), size_t(100000) / (len * a.size()));
                measure<false>(a, b, cutoff, reps, sink);
                measure<true>(a, b, cutoff, reps, sink);
                std::vector<double> old, updated, forced, conservative;
                for (int trial = 0; trial < 7; ++trial) {
                    if (trial % 2) {
                        updated.push_back(measure<true>(a, b, cutoff, reps, sink));
                        old.push_back(measure<false>(a, b, cutoff, reps, sink));
                    }
                    else {
                        old.push_back(measure<false>(a, b, cutoff, reps, sink));
                        updated.push_back(measure<true>(a, b, cutoff, reps, sink));
                    }
                    if (sizeof(CharT) > 1) {
                        forced.push_back(measure<true>(a, b, cutoff, reps, sink, 1024));
                        conservative.push_back(measure<true>(a, b, cutoff, reps, sink, 512));
                    }
                }
                std::sort(old.begin(), old.end());
                std::sort(updated.begin(), updated.end());
                std::cout << label << ',' << len << ',' << (near ? "near" : "random")
                          << ',' << cutoff << ',' << old[3] << ',' << updated[3]
                          << ',' << old[3] / updated[3];
                if (!forced.empty()) {
                    std::sort(forced.begin(), forced.end());
                    std::sort(conservative.begin(), conservative.end());
                    std::cout << ',' << forced[3] << ',' << old[3] / forced[3]
                              << ',' << conservative[3] << ',' << old[3] / conservative[3];
                } else std::cout << ",,,,";
                std::cout << '\n';
            }
        }
    }
    if (sink < 0.0) std::abort();
}

template <typename CharT, typename Scorer>
double measure_cached(const Scorer& scorer, const std::vector<std::basic_string<CharT>>& candidates,
                      double cutoff, size_t reps, volatile double& sink)
{
    const auto start = std::chrono::steady_clock::now();
    double sum = 0;
    for (size_t k = 0; k < reps; ++k)
        for (const auto& b : candidates) sum += scorer(b, cutoff);
    sink = sink + sum;
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count()
        / static_cast<double>(reps * candidates.size());
}

template <typename CharT>
void benchmark_cached(const char* label, std::mt19937& rng, uint32_t offset, size_t alphabet)
{
    volatile double sink = 0;
    for (size_t len : {size_t(64),size_t(65),size_t(128),size_t(256),size_t(512),size_t(1000),size_t(10000)}) {
        const auto a = random_string<CharT>(len, alphabet, rng, offset);
        auto P = rd::make_range(a);
        const rd::BlockPatternMatchVector baseline(P);
        const rapidfuzz::CachedJaro<CharT> indexed(a);
        auto old_score = [&](const std::basic_string<CharT>& b, double cutoff) {
            return rd::jaro_similarity(baseline, P, rd::make_range(b), cutoff);
        };
        auto new_score = [&](const std::basic_string<CharT>& b, double cutoff) {
            return indexed.similarity(b, cutoff);
        };

        for (int shape = 0; shape < 3; ++shape) {
            size_t target_len = shape == 0 ? len : shape == 1 ? std::max(size_t(1), len / 8) : len * 4;
            std::vector<std::basic_string<CharT>> candidates;
            for (int i = 0; i < 24; ++i)
                candidates.push_back(random_string<CharT>(target_len, alphabet, rng, offset));
            for (const auto& b : candidates)
                if (old_score(b, 0.0) != new_score(b, 0.0)) std::exit(1);
            for (double cutoff : {0.0, 0.95}) {
                size_t reps = std::max(size_t(1), size_t(100000) / (target_len * candidates.size()));
                if (!rd::jaro_length_filter(len, target_len, cutoff))
                    reps = std::max(reps, size_t(1000000) / candidates.size());
                std::vector<double> old, updated;
                measure_cached(old_score, candidates, cutoff, reps, sink);
                measure_cached(new_score, candidates, cutoff, reps, sink);
                for (int trial = 0; trial < 7; ++trial) {
                    if (trial % 2) {
                        updated.push_back(measure_cached(new_score, candidates, cutoff, reps, sink));
                        old.push_back(measure_cached(old_score, candidates, cutoff, reps, sink));
                    } else {
                        old.push_back(measure_cached(old_score, candidates, cutoff, reps, sink));
                        updated.push_back(measure_cached(new_score, candidates, cutoff, reps, sink));
                    }
                }
                std::sort(old.begin(), old.end());
                std::sort(updated.begin(), updated.end());
                std::cout << "cached," << label << ',' << len << ',' << target_len << ',' << cutoff
                          << ',' << old[3] << ',' << updated[3] << ',' << old[3] / updated[3] << '\n';
                if (shape != 0) {
                    auto old_static = [&](const std::basic_string<CharT>& b, double c) {
                        return score<false>(a, b, c);
                    };
                    auto new_static = [&](const std::basic_string<CharT>& b, double c) {
                        return score<true>(a, b, c);
                    };
                    old.clear();
                    updated.clear();
                    measure_cached(old_static, candidates, cutoff, reps, sink);
                    measure_cached(new_static, candidates, cutoff, reps, sink);
                    for (int trial = 0; trial < 7; ++trial) {
                        if (trial % 2) {
                            updated.push_back(measure_cached(new_static, candidates, cutoff, reps, sink));
                            old.push_back(measure_cached(old_static, candidates, cutoff, reps, sink));
                        } else {
                            old.push_back(measure_cached(old_static, candidates, cutoff, reps, sink));
                            updated.push_back(measure_cached(new_static, candidates, cutoff, reps, sink));
                        }
                    }
                    std::sort(old.begin(), old.end());
                    std::sort(updated.begin(), updated.end());
                    std::cout << "static-asymmetric," << label << ',' << len << ',' << target_len
                              << ',' << cutoff << ',' << old[3] << ',' << updated[3]
                              << ',' << old[3] / updated[3] << '\n';
                }
            }
        }
    }
    if (sink < 0.0) std::abort();
}

template <typename CharT>
void check_shared_cache(std::mt19937& rng, uint32_t offset)
{
    const auto a = random_string<CharT>(1024, 128, rng, offset);
    std::vector<std::basic_string<CharT>> targets;
    std::vector<double> expected;
    const rd::BlockPatternMatchVector bits(rd::make_range(a));
    for (int i = 0; i < 24; ++i) {
        targets.push_back(random_string<CharT>(128 + i * 97, 128, rng, offset));
        expected.push_back(rd::jaro_similarity(bits, rd::make_range(a), rd::make_range(targets.back()), 0.0));
    }
    const rapidfuzz::CachedJaro<CharT> cache(a);
    const auto copy = cache;
    std::atomic<bool> good(true);
    auto worker = [&](const rapidfuzz::CachedJaro<CharT>& scorer) {
        for (int repeat = 0; repeat < 8; ++repeat)
            for (size_t i = 0; i < targets.size(); ++i)
                if (scorer.similarity(targets[i]) != expected[i]) good.store(false);
    };
    std::thread t1([&] { worker(cache); });
    std::thread t2([&] { worker(cache); });
    std::thread t3([&] { worker(copy); });
    t1.join(); t2.join(); t3.join();
    if (!good.load()) std::exit(1);
}

int main(int argc, char**)
{
    std::mt19937 rng(0x4a61726f);
    correctness<char>(rng, 0);
    correctness<char>(rng, 128);
    correctness<char32_t>(rng, 0x400);
    correctness<char32_t>(rng, 0);
    // Mixed element types must still take the bit-parallel fallback.
    const auto bytes = random_string<char>(513, 26, rng, 65);
    const std::u32string wide(bytes.begin(), bytes.end());
    check(bytes, wide);
    check(wide, bytes);
    for (size_t p : {size_t(32),size_t(65),size_t(128),size_t(512),size_t(1024)})
        for (size_t n : {size_t(1),size_t(17),size_t(64),size_t(65),size_t(256),size_t(2048),size_t(4096)}) {
            check(random_string<char>(p, 26, rng, 65), random_string<char>(n, 26, rng, 65));
            check(random_string<char32_t>(p, 128, rng, 0x400), random_string<char32_t>(n, 128, rng, 0x400));
        }
    check_shared_cache<char>(rng, 0);
    check_shared_cache<char32_t>(rng, 0x400);
    // Wide, high-cardinality, disjoint and sparse matching alphabets.
    correctness<char16_t>(rng, 0x1000);
    mixed_correctness(rng);
    for (size_t len : {size_t(65), size_t(128), size_t(256), size_t(512), size_t(2048)}) {
        auto a = random_string<char32_t>(len, len * 4, rng, 0x10000);
        auto b = random_string<char32_t>(len, len * 4, rng, 0x10000);
        check(a, b);
        check(b, a);
        b = random_string<char32_t>(len, len * 4, rng, 0x80000);
        check(a, b);
        std::vector<uint64_t> x(a.begin(), a.end()), y(a.begin(), a.end());
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = (x[i] << 32) | i;
            y[i] = x[i];
        }
        std::reverse(y.begin(), y.end());
        check(x, y);
    }
    std::cout << "Exact score comparisons passed: " << comparisons << '\n';
    if (argc > 1) return 0;
    std::cout << "alphabet,length,distribution,cutoff,bitparallel_ns,indexed_ns,speedup,threshold1024_ns,threshold1024_speedup,threshold512_ns,threshold512_speedup\n";
    benchmark<char>("ASCII-26", rng, 65, 26);
    benchmark<char>("ASCII-2", rng, 65, 2);
    benchmark<char32_t>("Unicode-128", rng, 0x400, 128);
    benchmark<char16_t>("UTF16-128", rng, 0x400, 128);
    benchmark<char32_t>("Unicode-4096", rng, 0x10000, 4096);
    std::cout << "mode,alphabet,pattern_length,target_length,cutoff,bitparallel_ns,indexed_ns,speedup\n";
    benchmark_cached<char>("ASCII-26", rng, 65, 26);
    benchmark_cached<char32_t>("Unicode-128", rng, 0x400, 128);
    benchmark_cached<char16_t>("UTF16-128", rng, 0x400, 128);
    benchmark_cached<char32_t>("Unicode-4096", rng, 0x10000, 4096);
}
