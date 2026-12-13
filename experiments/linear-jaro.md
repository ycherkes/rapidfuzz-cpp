# Position-index Jaro experiment

Base: rapidfuzz/rapidfuzz-cpp@a8127f1acfd8815b0c8f618bfbd35bacbb1ed9ae.

This branch tests the forward-only position chains used in [Raffinert.FuzzySharp](https://github.com/Raffinert/Raffinert.FuzzySharp/blob/master/FuzzySharp/Utils/JaroPositionIndex.cs). For each symbol, the current position moves only forward as the matching window advances. The resulting flags are passed through RapidFuzz's original common-character filter, transposition counting and score formula. Matching is linear in the sequence lengths for byte types, expected linear for wider symbols using a hash table.

The experimental static dispatch uses the new index only when both remaining sequences exceed 64 elements and their integral element types match. Short inputs, mixed types, public cached scorers and MultiJaro stay unchanged. A reusable index API is included for a later cached experiment, not yet wired into public cached scorers. No claim is made that 65 is the final dispatch threshold.

The A/B executable runs the original static bit-parallel path and the experimental public path in the same binary, validates each score (including cutoff boundaries and Jaro-Winkler), then measures identical generated pairs with alternating order and median-of-seven trials.

```sh
g++ -std=c++11 -O3 -DNDEBUG -march=native -ffp-contract=off -I. experiments/linear-jaro.cpp -o jaro-bench
./jaro-bench
```

The workflow is for the fork's experiment branch only. Before submitting upstream, evaluate the crossover, add cached-scorer integration if beneficial, check asymmetric lengths and allocator costs, and run the upstream test matrix. Remove the experiment-specific workflow from any upstream PR.
