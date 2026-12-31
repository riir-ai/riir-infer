# Query-mean pooling in the LSA index
**Status:** Test only. Plan 627, Issue 1354. Claude verdict DEFER.

The frozen screen (Issue 1354; bars in the [parked row](../.research/WAITING.md)) at
`954b5589` rejected both candidates in `b2a1c2cb`. For example, exponential
weighting recorded three more aligned hits than SUM but three fewer orthogonal
and four fewer reversed hits. No candidate came within ten percentage points
of unpooled recall in any family. SUM stays unchanged.

Each cell reports top-four hits / correct rank positions / query dots.
Hits and ranks each have 256 opportunities across 64 synthetic queries.
The oracle scores all 128 raw keys. Every indexed arm uses Ward, 16
centroids and a calibrated threshold. Pooled arms rescore 16 raw keys
after expanding four selected windows. Unpooled search scores raw keys
directly and reuses their order.

| Family | Unpooled | SUM | Sigmoid | Exponential reference |
|---|---|---|---|---|
| Aligned | 207 / 165 / 3165 | 107 / 46 / 2713 | 107 / 42 / 2616 | 110 / 47 / 2653 |
| Orthogonal | 222 / 196 / 3608 | 108 / 58 / 2697 | 107 / 59 / 2703 | 105 / 58 / 2674 |
| Reversed | 231 / 205 / 3554 | 104 / 43 / 2761 | 102 / 41 / 2746 | 100 / 41 / 2662 |

Query dots count centroid, candidate and rescore work, excluding the oracle.
Construction uses 128 Ward input rows unpooled or 32 pooled and 1024
threshold dots per arm. Weighted arms add a 64-row calibration mean and
128 probe dots. SUM preserves magnitude while weighted means normalize
within a window. The screen compares those actual methods, so it cannot
isolate the effect of weighting from scale. Counts exclude merge work,
sorting and exponentials. This is a small CPU correctness fixture with
matched noise across directions. It establishes no model or latency claim.

Run with Rust 1.99.0 from the repository root.

```sh
for feature in lsa_bucket lsa_query_pool; do
  cargo test --locked --no-default-features --features "$feature" --lib lsa_bucket:: -- --nocapture
  cargo test --locked --no-default-features --features "$feature" --test lsa_bucket_g4_alloc
  cargo clippy --locked --no-default-features --features "$feature" --lib --tests -- -D warnings
done
```

Both configurations matched the pre-change SUM byte digest across 20
dimension/window combinations. The allocation check in `b2a1c2cb` runs
in a dedicated binary. The old unit test never registered its allocator.
The new counter must observe cold scratch growth before checking warmed
normal and fallback searches. The research probe compiles only in tests.

## Retention after pooling

Plan 627 control `305f76a3` fixes the scores before comparing selection rules.
For masses `[0, 0, 4, 2, 2, 0]`, both top-k with k = 2 and the shortest
75% prefix choose blocks 2 and 3. The inclusive 75% threshold also admits
block 4 because it ties block 3. Forced sink blocks 0 and 1 bring the
respective counts to 4, 4 and 5. Compare actual retained counts when
pricing these arms. This is an exact CPU reference for the two mass rules
and a check of the production bucket ranking. GPU rounding, real capture
recall and latency still require separate measurements.
