/* SPDX-License-Identifier: MIT */
// Crossover search for the position-index thresholds.
//   static: original bit-parallel path vs forced position index over a grid of
//           lengths and alphabet sizes (random and near-duplicate pairs).
//   cached: original BlockPatternMatchVector cache vs CachedJaro over pattern
//           and text lengths, including a byte pattern against UTF-32 text.
// Each cell is the median of 7 alternating trials; ratio > 1 means the new
// code is faster. Build: -std=c++11 -O3 -DNDEBUG (no fast-math).
#include <rapidfuzz/distance/Jaro.hpp>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace rd = rapidfuzz::detail;
static volatile double sink = 0;

template <typename F>
double time_ns(F&& f, size_t reps, size_t per_rep)
{
    const auto start = std::chrono::steady_clock::now();
    double sum = 0;
    for (size_t k = 0; k < reps; ++k) sum += f();
    sink = sink + sum;
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() /
           static_cast<double>(reps * per_rep);
}

template <typename Old, typename New>
void ab(Old&& old_f, New&& new_f, size_t reps, size_t per_rep, double& old_ns, double& new_ns)
{
    std::vector<double> o, n;
    time_ns(old_f, reps, per_rep);
    time_ns(new_f, reps, per_rep);
    for (int trial = 0; trial < 7; ++trial) {
        if (trial % 2) {
            n.push_back(time_ns(new_f, reps, per_rep));
            o.push_back(time_ns(old_f, reps, per_rep));
        }
        else {
            o.push_back(time_ns(old_f, reps, per_rep));
            n.push_back(time_ns(new_f, reps, per_rep));
        }
    }
    std::sort(o.begin(), o.end());
    std::sort(n.begin(), n.end());
    old_ns = o[3];
    new_ns = n[3];
}

template <typename CharT>
std::basic_string<CharT> gen(size_t len, size_t alphabet, std::mt19937& rng, uint32_t offset)
{
    std::basic_string<CharT> s;
    s.reserve(len);
    for (size_t i = 0; i < len; ++i) s.push_back(static_cast<CharT>(offset + rng() % alphabet));
    return s;
}

template <typename CharT>
void static_grid(const char* label, uint32_t offset, std::mt19937& rng)
{
    for (size_t alphabet : {size_t(16), size_t(64), size_t(128), size_t(256), size_t(512), size_t(1024),
                            size_t(4096), size_t(65536)}) {
        if (sizeof(CharT) == 1 && alphabet > 256) continue;
        for (size_t len : {size_t(65), size_t(96), size_t(128), size_t(192), size_t(256), size_t(384),
                           size_t(512), size_t(768), size_t(1024), size_t(2048)}) {
            for (int near = 0; near <= 1; ++near) {
                std::vector<std::basic_string<CharT>> a, b;
                for (int i = 0; i < 16; ++i) {
                    a.push_back(gen<CharT>(len, alphabet, rng, offset));
                    auto c = near ? a.back() : gen<CharT>(len, alphabet, rng, offset);
                    if (near)
                        for (size_t k = 0; k < std::max(size_t(1), len / 50); ++k)
                            c[rng() % len] = static_cast<CharT>(offset + rng() % alphabet);
                    b.push_back(c);
                    if (rd::jaro_similarity_impl<false>(rd::make_range(a.back()), rd::make_range(c), 0.0) !=
                        rd::jaro_similarity_impl<true>(rd::make_range(a.back()), rd::make_range(c), 0.0, 65))
                        std::exit(1);
                }
                const size_t reps = std::max(size_t(1), size_t(200000) / (len * a.size()));
                auto run = [&](bool indexed) {
                    double s = 0;
                    for (size_t i = 0; i < a.size(); ++i)
                        s += indexed ? rd::jaro_similarity_impl<true>(rd::make_range(a[i]),
                                                                      rd::make_range(b[i]), 0.0, 65)
                                     : rd::jaro_similarity_impl<false>(rd::make_range(a[i]),
                                                                       rd::make_range(b[i]), 0.0);
                    return s;
                };
                double o, n;
                ab([&] { return run(false); }, [&] { return run(true); }, reps, a.size(), o, n);
                std::cout << "static," << label << ',' << alphabet << ',' << len << ','
                          << (near ? "near" : "random") << ',' << o << ',' << n << ',' << o / n << '\n';
            }
        }
    }
}

template <typename CharT, typename TextT>
void cached_grid(const char* label, size_t alphabet, uint32_t offset, std::mt19937& rng)
{
    for (size_t len : {size_t(65), size_t(100), size_t(129), size_t(130), size_t(160), size_t(200), size_t(256),
                       size_t(512), size_t(1000), size_t(4000)}) {
        const auto a = gen<CharT>(len, alphabet, rng, offset);
        const auto P = rd::make_range(a);
        const rd::BlockPatternMatchVector baseline(P);
        const rapidfuzz::CachedJaro<CharT> cached(a);
        for (size_t t : {size_t(1), size_t(4), size_t(16), size_t(48), size_t(64), len / 4, len / 2, len,
                         len * 2, len * 4}) {
            if (!t) continue;
            std::vector<std::basic_string<TextT>> texts;
            for (int i = 0; i < 16; ++i) {
                // Mostly within the pattern's alphabet; also stray symbols.
                auto s = gen<TextT>(t, alphabet + alphabet / 8, rng, offset);
                texts.push_back(s);
                if (rd::jaro_similarity(baseline, P, rd::make_range(s), 0.0) != cached.similarity(s, 0.0))
                    std::exit(2);
            }
            const size_t reps = std::max(size_t(4), size_t(200000) / ((t + len / 64 + 8) * texts.size()));
            double o, n;
            ab(
                [&] {
                    double s = 0;
                    for (const auto& x : texts) s += rd::jaro_similarity(baseline, P, rd::make_range(x), 0.0);
                    return s;
                },
                [&] {
                    double s = 0;
                    for (const auto& x : texts) s += cached.similarity(x, 0.0);
                    return s;
                },
                reps, texts.size(), o, n);
            std::cout << "cached," << label << ',' << len << ',' << t << ',' << o << ',' << n << ',' << o / n
                      << '\n';
        }
    }
}

int main(int argc, char** argv)
{
    std::mt19937 rng(0x43726f73);
    const char* what = argc > 1 ? argv[1] : "all";
    const bool all = !std::strcmp(what, "all");
    if (all || !std::strcmp(what, "static")) {
        std::cout << "mode,type,alphabet,length,distribution,old_ns,new_ns,speedup\n";
        static_grid<char>("char", 0, rng);
        static_grid<char32_t>("char32", 0x400, rng);
        static_grid<char16_t>("char16", 0x400, rng);
    }
    if (all || !std::strcmp(what, "cached")) {
        std::cout << "mode,workload,pattern_length,text_length,old_ns,new_ns,speedup\n";
        cached_grid<char, char>("ASCII-26", 26, 65, rng);
        cached_grid<char, char>("ASCII-2", 2, 65, rng);
        cached_grid<char, char32_t>("char-vs-UTF32-26", 26, 65, rng);
        cached_grid<char32_t, char32_t>("Unicode-128", 128, 0x400, rng);
        cached_grid<char16_t, char16_t>("UTF16-128", 128, 0x400, rng);
        cached_grid<char32_t, char32_t>("Unicode-4096", 4096, 0x10000, rng);
        cached_grid<char32_t, char>("UTF32-vs-char-128", 128, 0, rng);
    }
    if (sink < 0) std::abort();
}
