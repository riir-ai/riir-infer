# Bench 1319 — i1304 GDN closed-form jump-step POC: correctness cells + the two-weight law

> **Status:** RECORD — correctness cells landed (m3, load-independent, determinism receipt byte-identical ×2); the `--latency` cell pending the quiet-bmo rig job (job id recorded below when booked).
> **Issue:** `riir-infer/.issues/1304_gdn_closed_form_jump_step_poc.md` (lease zed-51331894@m3 exp 2026-12-11T20:09Z).
> **Provenance:** correctness lane — load-independent by construction (no wall numbers; the i1221_t4 precedent), run on m3 under sibling load, disclosed. Determinism: two full runs byte-identical (`diff` empty). Latency cell: bmo exclusive/shared + `bench_preflight` PROVENANCE, pending.

## What ran

`cargo run --release --features deltanet_inference --example i1304_jump_step_poc` (commit <sha>):
the recurrence mirrored from `deltanet::forward::gated_deltanet_step_inplace` (decay → read
the DECAYED state → delta write; per-head scalars β = sigmoid, a = exp(g); k L2-normalized).

## Gates

| Gate | Result |
|---|---|
| G1 dyadic bit-identity — decay-only v=0 AND the closed-form write jump, C ∈ {2,4,8}, + comparator canary | **PASS** (bit-identical, all arms; the canary proves the comparator fires) |
| G2 identity arm C=1 | **PASS** (the corpus rule's `c_eff=1` carve-out, riir-refine entries_gpu_183 R1) |

The falsifier story (the issue's law, kept honest): bit-identity of decay-only parity is
untestable with random values — float ASSOCIATION alone breaks it (`(s·a)·a` vs `s·fl(a·a)`).
The gate therefore runs in EXACT arithmetic: every fixture input dyadic (k = [0.5; 4], the
exact unit-norm dyadic key), so every product/sum in both arms is exact in f64 — scan and
jump both compute the exact real value and must agree bit-for-bit. **The gate FIRED once
during authoring — on a wrong-side-operator algebra error in the first draft of the write
composition (left-action `(I−βkkᵀ)·(vkᵀ)` instead of right-action `(vkᵀ)·(I−βkkᵀ)`); the
corrected derivation follows. Never fixed a tolerance; the algebra was fixed.**

## The closed form (constant gates + unit-norm k, derived twice, pinned by G1)

```text
S_C = a^C·S₀·(I − β_eff(C)·kkᵀ) + (β·u)·v·kᵀ
β_eff(C) = 1 − (1−β)^C                 // the state-projection weight (the composition PHOTON carries)
u        = Σ_{m=0}^{C-1} (a(1−β))^m    // the write's geometric survival
```

Each accumulated write satisfies `(vkᵀ)·(I−β_m kkᵀ) = (1−β_m)·vkᵀ` — with constant `(k, v)`
there is NO direction mixing. The exact advance carries TWO composed β weights: the
projection `β_eff(C)` and the write `β·u` (both in (0,1); `β·u ≤ 1−(1−β)^C < 1` since a ≤ 1).

## Arms

- **A1 naive-jump f64 envelope** (rel L2 vs scan, max over 8 seeds; the folded step at
  `c_eff = C`): the write-weight gap `|β_eff(C) − β·u|` is the whole error — up to
  **2.97e-1** at (β=0.05, a=0.9, C=8); monotone in C; worst at slow decay × small β.
- **A2 closed-form jump (the direct pass, both weights separately)**: worst rel err
  **6.253e-16** across the whole grid — **modelless-exact at the f64 rounding floor**
  (asserted ≤ 1e-12, panic on miss).
- **A1b decay-only f64 random arm**: worst rel 3.243e-16 — pure float-association
  rounding; the disclosure row (exact-arithmetic parity is G1's bit-identity).
- **A3 the two-gap law** (the folded step has ONE β where the exact advance needs TWO):

  | cell | β·u (β_eff(C)) | at c=C (proj exact) | at c* = β·u (write exact) | direct pass |
  |---|---|---|---|---|
  | fast-decay (β=.25, a=.90) | 0.7361 (0.9000) | 2.188e-1 | 6.336e-3 | **2e-16** |
  | mid (β=.10, a=.99) | 0.5530 (0.5695) | 2.638e-2 | 1.638e-3 | **3e-16** |
  | slow×strong (β=.90, a=.999) | 0.9999 (1.0000) | 1.059e-4 | 7.066e-6 | **2e-16** |
  | serving-class (β=.30, a=.995) | 0.9337 (0.9424) | 8.776e-3 | 5.673e-4 | **3e-16** |

  c=C and c* each zero ONE gap; the residual IS the other gap. **No single `c_eff` is
  exact** (except the degenerate β·u == β_eff(C)) — the PHOTON single-knob form cannot
  represent the exact constant-gate advance. The source's TWO trained per-head corrections
  (`beta_bias`, `v_scale`) map onto exactly these two weights; against the constant-gate
  math they buy nothing — their real burden is the varying-gate case (A5).
- **A4 f32 serving class** (H=32, d=128, C=8, β=0.3, a=0.995 — the REAL kernel
  `gated_deltanet_step_inplace` for scan (8 calls) and naive (1 call with folded gates);
  the closed-form jump is the direct pass; oracle = f64 scan on f32-rounded inputs so
  input rounding cancels from every comparison):

  | arm | rel err |
  |---|---|
  | f32 scan (real kernel, 8 calls) | 9.691e-8 ← the kernel's own drift floor |
  | f32 naive jump (1 call) | 6.020e-3 (62,122× the floor) |
  | **f32 closed-form (1 pass)** | **7.863e-8 — BELOW the scan's own floor** |

  The serving shape is literally ONE kernel call with folded gates (the direct pass adds
  one `kᵀv`-free scalar fold per head and reuses the kv dot already in the step's shape).
- **A5 varying-gates blocks** (per-step random β/a/k/v, naive composition, 32 blocks):
  rel err med ≈ 0.7–1.0 at C ∈ {2,4,8} — **the composition is useless under varying
  gates as-is**; that residual is the trained corrections' burden in the source. A
  modelless serving lane must bound it and never claim the constant-gate exactness there.

## Verdict (modelless half)

1. **Decay-only composition: exact** (G1 bit-identity; the issue's core claim HOLDS).
2. **Write path: the naive β_eff jump is a real approximation** (up to 0.30 rel in f64,
   6e-3 in f32 at the serving-class cell) — the exact advance needs the TWO composed
   weights (`β_eff(C)` projection, `β·u` write) carried separately.
3. **The modelless exact jump exists**: the direct pass (one kv-dot per row + scalar
   folds, no division, no new kernel) is bit-exact in exact arithmetic (G1) and sits
   BELOW the real kernel's own f32 drift floor (A4). **Better than the source's
   single-knob + two-trained-corrections shape for the constant-gate block.**
4. **The trained corrections' true burden is A5** (varying gates) — unmeasured here
   beyond the naive envelope; a distilled-adapter lane (Plan 735 shape) owns that half.
5. **GOAT decision (issue task 5)**: the corpus rule already landed (riir-refine
   entries_gpu_183 R1, B479) with its GOAT cell pre-registered; this POC's candidate
   rider for that rule: the two-weight exact form (the rule's "EXACT only when c_eff=C
   and (k,v) constant AND unit-norm k" gains the sharper statement — c_eff=C alone is
   still approximate on the write; the exact constant-gate jump needs the direct pass).
   Routed to the distill lane via this record; never landed directly from this issue.

## Latency cell (pending)

Booked: bmo job `01a25c85-0397-7181-b594-37c98268a495` (Shared lane), worktree `riir-infer@5df0cdda` (the landed sha), mirror `katgpt-rs@04754f5e1`; mail to zed-51331894@m3 at start/end. Booking 1 (`01a25c83-e793`) FAILED at setup — the command ran at the mirror ROOT (no `cd riir-infer &&` prefix; cargo found no manifest) — re-booked with the prefix; the failure is the disclosure, the rerun the cell. The cell self-refuses above 1m load 6.0 (the preflight ceiling) — a refusal mail is the honest outcome and stays the record. Harvest + PROVENANCE appended here on the end mail.

> Sync note for the record: bmo's clone fetches from amo (the fleet hub), and amo's WORKING clone is a sibling lane's active workspace — its local develop (what bmo's fetch serves) lagged the GitHub push, so the job's sha was made resolvable by a URL fetch straight from GitHub into bmo's clone (objects only; no config change, no working-tree touch). The chain amo→bmo serves LOCAL branches — a hub-sync gap class worth the fleet's sync lane knowing about.
