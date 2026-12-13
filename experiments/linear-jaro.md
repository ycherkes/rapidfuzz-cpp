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
