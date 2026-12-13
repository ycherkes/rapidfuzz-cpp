# Position-index Jaro experiment

Base: rapidfuzz/rapidfuzz-cpp@a8127f1acfd8815b0c8f618bfbd35bacbb1ed9ae.

This branch tests the forward-only position chains used in [Raffinert.FuzzySharp](https://github.com/Raffinert/Raffinert.FuzzySharp/blob/master/FuzzySharp/Utils/JaroPositionIndex.cs). For each symbol, the current position moves only forward as the matching window advances. The resulting flags are passed through RapidFuzz's original common-character filter, transposition counting and score formula. Matching is linear in the sequence lengths for byte types, expected linear for wider symbols using a hash table.

The second experiment replaces the node-based unordered_map with RapidFuzz GrowingHashmap. Both static and cached dispatch use provisional thresholds of 65 for byte elements and 512 for wider elements; both remaining lengths must meet the threshold. Mixed types, short inputs and MultiJaro retain the original path. Cached scorers preserve the original bit-vector cache for fallback and additionally share an immutable position index; each comparison copies its cursors. This increases construction memory and must be measured before upstream submission. The benchmark also forces the wider-symbol index at 65 to find its crossover.

The A/B executable runs the original static bit-parallel path and the experimental public path in the same binary, validates each score (including cutoff boundaries and Jaro-Winkler), then measures identical generated pairs with alternating order and median-of-seven trials.

```sh
g++ -pthread -std=c++11 -O3 -DNDEBUG -march=native -ffp-contract=off -I. experiments/linear-jaro.cpp -o jaro-bench
./jaro-bench
```

The workflow is for the fork's experiment branch only. Before submitting upstream, evaluate the crossover, cached construction/allocation costs, asymmetric lengths and regressions, and run the upstream test matrix. Remove the experiment-specific workflow from any upstream PR.

The separate allocation executable counts calls to global new/new[] and total requested bytes for static comparisons, cached construction, and cached matching. These are allocation totals, not peak memory or retained size. The timed benchmark does not use this instrumentation. Asymmetric comparisons (1:8 and 4:1) are measured for both static and cached paths.

## Third experiment

Compact uint32_t position links (and head/cursor entries) replace size_t on the position path. The original path handles patterns that cannot be represented in 32 bits. The link array is allocated without redundant initialization; all entries are assigned in the reverse build pass. Allocation-heavy position matching is isolated in noinline helpers to reduce pressure on short/early-rejected comparisons. Candidate wider-element threshold is now 128; the benchmark retains explicit 65 and 512 variants. Additional workloads cover UTF-16, high-cardinality Unicode, sparse/disjoint matches and uint64_t values. Length-rejected timings run at least approximately one million comparisons per sample. The cached bit-vector fallback remains eager until the compact-index memory savings and fallback workloads have been measured.

## Fourth experiment

The third run exposed static high-cardinality regressions at 128 and 256 and near-match regressions at 512. Restore a conservative static wide-element threshold of 1024 (on post-prefix lengths), while retaining 128 for cached wide elements because construction is amortized. Add cached UTF-16 and high-cardinality workloads to validate that separate threshold. Byte dispatch remains unchanged. This deliberately avoids a per-call alphabet sampling heuristic until evidence warrants its cost.

## Fifth experiment

Profiling the high-cardinality regression showed that index construction, not matching, dominated: the symbol map grew from eight entries and the cursor vector reallocated per new symbol (about 13 ns per element at length 256 with a 4096-symbol alphabet). The index now reserves the wide-symbol cursors once and uses its own open-addressing map, sized up front for min(length, 1024) symbols, with Fibonacci hashing and linear probing. Construction at that size drops from 3.3 µs to 1.3 µs. With it the index wins across the static length × alphabet grid (`linear-jaro-crossover.cpp static`, alphabets 16–65536, lengths 96–2048; parity at 65), so byte and wider elements share one threshold of 65 and no alphabet heuristic is needed.

Symbols are keyed exactly like BlockPatternMatchVector (char as an unsigned byte, every other integral type as `uint64_t`). The index therefore also serves mixed integral element types, such as a byte pattern against UTF-32 text; transpositions still use the C++ comparison of the original code. The differential test covers mixed pairs straddling 0, 127/128, 255/256 and negative values; a mutation that keys `signed char` like `unsigned char` makes it fail.

Cached scorers no longer keep both structures for long patterns. Patterns of 65–129 elements keep the bit vectors for the single-word path and add the index for multiword comparisons; from 130 elements on, the single-word path is unreachable after `jaro_bounds()`, so only the index is built (bit vectors take 32 bytes per byte element; the index 4 bytes plus 1 KiB). Text element types without integral keys build a temporary BlockPatternMatchVector, as the uncached scorer does. Matching against a shared index no longer copies a vector per call: texts of at most 64 elements (or much shorter than a large cursor set) materialize only the cursors they touch in a small hash table; otherwise cursors are copied to the stack (256 direct plus up to 768 wide), falling back to the heap above that.

The 256 direct cursors stay inline in the index object. Moving them into a heap vector together with the wide cursors cost GCC 5–25% on byte inputs even with fewer instructions; the matching loop also keeps the text length and flag pointers in locals, because `uint64_t` flag stores may alias a `size_t` length and forced reloads.

```sh
g++ -std=c++11 -O3 -DNDEBUG -march=native -ffp-contract=off -I. experiments/linear-jaro-crossover.cpp -o jaro-crossover
./jaro-crossover static   # or: cached, all
```
