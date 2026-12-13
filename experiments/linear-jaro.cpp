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
        comparisons += 2;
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

template <bool Indexed, typename CharT>
double measure(const std::vector<std::basic_string<CharT>>& a,
               const std::vector<std::basic_string<CharT>>& b,
               double cutoff, size_t reps, volatile double& sink)
{
    const auto start = std::chrono::steady_clock::now();
    double sum = 0;
    for (size_t k = 0; k < reps; ++k)
        for (size_t i = 0; i < a.size(); ++i)
            sum += score<Indexed>(a[i], b[i], cutoff);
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
                std::vector<double> old, updated;
                for (int trial = 0; trial < 7; ++trial) {
                    if (trial % 2) {
                        updated.push_back(measure<true>(a, b, cutoff, reps, sink));
                        old.push_back(measure<false>(a, b, cutoff, reps, sink));
                    }
                    else {
                        old.push_back(measure<false>(a, b, cutoff, reps, sink));
                        updated.push_back(measure<true>(a, b, cutoff, reps, sink));
                    }
                }
                std::sort(old.begin(), old.end());
                std::sort(updated.begin(), updated.end());
                std::cout << label << ',' << len << ',' << (near ? "near" : "random")
                          << ',' << cutoff << ',' << old[3] << ',' << updated[3]
                          << ',' << old[3] / updated[3] << '\n';
            }
        }
    }
    if (sink < 0.0) std::abort();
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
    std::cout << "Exact score comparisons passed: " << comparisons << '\n';
    if (argc > 1) return 0;
    std::cout << "alphabet,length,distribution,cutoff,bitparallel_ns,indexed_ns,speedup\n";
    benchmark<char>("ASCII-26", rng, 65, 26);
    benchmark<char>("ASCII-2", rng, 65, 2);
    benchmark<char32_t>("Unicode-128", rng, 0x400, 128);
}
