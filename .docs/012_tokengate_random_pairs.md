# TokenGate random-K comparisons

[Plan 622 T3.5](../.plans/622_tokengate_keybias_pruned_prefill_lane.md) needs the same mask in each model. The summary table selects the lowest continuation loss, while the retrieval floor takes its own best repetition. Those winners can differ. Issue 1345 added a per-seed report in `d0bbca93` so comparisons can include every repetition.

## Reproduce the alignment check

From the repository root with the default 0.8B checkpoint and chat corpus available, use fresh output paths. This small test runs the same model twice.

```sh
cargo build --release --features tokengate,deltanet_inference --bin tokengate_fourarm
bin="${CARGO_TARGET_DIR:-target}/release/tokengate_fourarm"
out=$(mktemp -d)
set -- --context 192 --needles 1 --ppl-tokens 4 --rand-reps 2 --k-fracs 0.25,0.5 --arms random --posture sel
"$bin" "$@" --random-report "$out/reference.json"
"$bin" "$@" --pair-with "$out/reference.json" --random-report "$out/replay.json"
```

Both flags are optional for existing summary runs. Pairing requires a new report path. Only use reports from successful processes. A mismatch refuses the second report. The check is order-sensitive, so reuse the same ordered fraction list and posture. Model paths alone cannot verify the weights. Record the checkpoint revision and digest separately.

## Read schema 1

- The BLAKE3 digest covers the prompt, answer and continuation in order. Each segment begins with its length. Lengths and token IDs are little-endian u64. The answer spans and prune layer must also agree.
- Each random row stores the derived u64 seed as decimal text, the exact f32 fraction bits, requested prunable count, posture and ordered kept indices including the scaffold. Pairing checks all rows before accepting the output.
- For each model subtract its own unpruned continuation loss from each row's continuation loss in nats per token. Compare those differences across aligned rows. For retrieval use each needle's loss increase against that model's unpruned loss and the harness threshold. The unpruned run is shared across seeds because only selection uses the seed.

## Release verification

On 2026-12-18 amo job `5ce83950` at `d0bbca93` passed the paired unit tests and strict binary Clippy. Two Qwen3.5-0.8B-Base-Q8_0 runs produced byte-identical JSON across two seeds and two fractions. Altering one kept index in the fourth row caused refusal without output. Reusing an existing path failed and left the report unchanged. The earlier job moved off its pinned checkout and is excluded.

This checks alignment on the CPU reference. The 27B comparison still requires a compatible ternary and dense GPU path. The verified Q8_0 reference stays pinned. Its 29,047,086,048 bytes exceed the measured 21 GB of available host RAM on the 4090 box before scratch and KV. No model substitution or serving change.
