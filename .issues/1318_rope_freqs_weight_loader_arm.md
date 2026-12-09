# Issue 1318: the `rope_freqs.weight` GGUF loader arm — the read never wired; llama3 rope-scaled checkpoints silently run plain frequencies

**Status:** OPEN — filed 2026-12-09 (zed-glm-m3@m3) by the i1254 close verdict (session `62cc5e88`, round 1 REVISE): the 1254 issue file was the only place recording this gap and it is closing — the gap moves here with an owner and a home.

**Claimed:** zed-glm-m3@m3, 1797197000, expires 2026-12-16T17:00:00+00:00

## The defect

Both llama GGUF loader paths hard-code `rope_freq_weights: None`
(`src/gguf_loader.rs:1731` the llama loader, `:1930` the second llama path —
the struct field + `build_rope_freq_table` consumer exist; **the tensor read
does not** — this file's `rope_freqs.weight` read exists in no ref). The only
`Some` in the repo is one unit test (`src/transformer/llama.rs:990`). A
rope-scaled checkpoint (llama3-class: llama-3.2-3B) **silently runs plain
RoPE frequencies** — not the model as trained. The riir-ai 932 record found
the half-landing and its fix `67b3d542` only made it compile.

**Measured consequence (recorded here because 1298/1308/1317 never mention
rope):** the i1254 A1 cross-arch arm's recipient was llama-3.2-3B — it ran
plain-RoPE, `rope_factors=false`, effect unmeasured (probably small at the
clamped context length; nobody measured). The 1298 verdict of record is
unaffected (ControlsUnclean was a refusal under the registered bars — a
stronger recipient can only move floors), but the condition belongs in the
record and this arm is a **prerequisite for any honest A1 retry** (the
retry-law NEW pre-registration would load its recipient through this path).

## The gate

1. A rope-scaled llama GGUF loads with `rope_freq_weights: Some(...)` — the
   `rope_freqs.weight` tensor read wired at BOTH loader sites (the read may
   need a ref/manifest note: the tensor is nonstandard, name the ref it
   comes from or the GGUF key spelling it is read under).
2. Parity: a reference forward on a llama3 rope-scaled checkpoint passes
   with the arm armed vs the reference implementation (the same class as the
   existing spec-match gates — pick the cheapest honest oracle: a
   known-answer vectors fixture over `build_rope_freq_table` + an
   end-to-end `next-token` parity against llama.cpp at a short context, the
   reflex/instinct G5 shape).
3. A plain-RoPE checkpoint (no `rope_freqs.weight` tensor) stays
   byte-identical to today's `None` posture — the arm is additive, the
   incumbent never moves (the env-switch law's shape: absence = `None`).

## Conditions recorded (Bench 1317's disposition + the 1298 rider)

- i1254 A1 ran `rope_factors=false` on the recipient; recorded in the 1254
  close row (HISTORY) + the Bench 1298 disposition rider.
- "Loader arm landed" is the THIRD re-open trigger on the 1254 record (next
  to the consumer-lane + self-map-ceiling triggers).

## Fixes referenced by the closing 1254 file

Both `gguf_loader.rs` comments now point at THIS issue (the close commit).
