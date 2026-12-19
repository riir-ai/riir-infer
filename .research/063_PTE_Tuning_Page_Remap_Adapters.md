# 063 — weird-silicon `02-pte-tuning`: page-table-remap recombination adapters, and the riir-infer answer

**Status:** DISTILLED — pending owner decision

## TL;DR

`02-pte-tuning` (the second surface of the twice-distilled weird-silicon repo — 03-lop3-net is
riir-refine Research 561) fine-tunes Qwen3-8B BF16 **without modifying one weight byte**: a learned
adapter is a sparse list of `4-KiB` page-pair recombination edits over the frozen weight file,
delivered at inference by the OS MMU (`mmap(MAP_FIXED | MAP_SHARED)` remapping individual pages of
the file's virtual mapping onto other pages **of the same file**). Adapters are 18.0–22.8 KiB
(89.7×–113.6× smaller than LoRA rank-8 on the same 8 layers), recover 99.27–99.66% of LoRA's
task-NLL gain on two narrow tasks, hot-switch live in 1.9–38 ms with the base file's SHA-256
bit-identical before and after, and share ALL base physical pages across processes (`MAP_SHARED`,
`Shared_Clean`).

Verdict here: **the delivery mechanism and the adapter class are lane intel for riir-infer's
overlay-adapter family — the RECOMBINATION class (beside deletion-mask RIMSK and surgical rank-1
merge; page-granular half-row/row-block splices, with whole-row relocation only in `swap` mode) —
not a refine-corpus rule.** The strongest open candidate this source hands us is
**modelless**: their own random-PTE control proves the SELECTION carries all the value, so a
census-guided deterministic swap search (block-level census consumed from our measurement lanes) is
the natural untrained selector — recorded as a fusion candidate, never claimed.

## Source

`github.com/alesha-pro/weird-silicon`, scoped to `02-pte-tuning/` — PIN
`063d4e43b0018a066648b13bc0c42a55a02f220c` (single squashed commit "Initial release", tip
2026-12-16T21:13+03:00, MIT in-tree). ~2,281 lines: `pte_module.py` (422) + `train_eval.py` (547) +
`pte_mmu_demo.c` (530) + `libpte_mmu.c` (79) read in full this session; `live_mmu_generate.py`
(216) attach mechanics read; `build_datasets.py`/`extract_backing.py`/`inspect_geometry.py`/
`cuda_vmm_probe.cu` skimmed (dataset plumbing + the granularity probe). Same author lineage as the
distilled maya-inkling (B379), llm.asm (B436), and 03-lop3-net (refine Research 561).

## Mechanism (read at the pin)

**Representation.** A wrapped `gate_proj` partitions its weight **pages** into groups of
`group_size = 32` (strategy `norm_diverse`: sort pages by L2 norm, transpose-interleave so every
group spans the full norm spectrum — `pte_module.py:38-43`); per (group, page-slot) a learned
logit row picks WHICH page of the group occupies that page slot (identity = diagonal;
`_routing_matrix` pte_module.py:157-194). The edit primitive is **page-granular block
recombination, not whole-row permutation**: in the Qwen3-8B layout a BF16 row is 8,192 B = 2
pages, and the two half-rows are routed SEPARATELY (`two_pages_per_row`, pte_module.py:57-61,
86-97: left pages remap among left pages, right among right, with their own groups and logits) —
the forward splits the input and weight halves, computes two partial outputs, routes each through
its own permutation, and ADDS them (`out = hl_out + hr_out`, forward :218-234). The adapted
linear functional at output slot k is therefore
`x·W'[k] = x_left·W[a, :2048] + x_right·W[b, 2048:]` — a NEW vector assembled from the
left-half block of base row a and the right-half block of base row b (a half-row splice; the
row-vector level is expressive, while every 4-KiB block still consists of pretrained bytes). Only
the Qwen3-0.6B layout (`multi_rows_per_page`, 2 rows per page) is a true whole-row-block
permutation. Modes (`train_eval.py:268`): the DEFAULT `--mode remap` is a dst←src OVERWRITE —
non-bijective, the dst page is lost and the src page appears twice; the headline adapters are
`swap` mode (2,919 pairs → 5,838 live remaps, README) — "relocation" is literally true only in
swap mode. Export = `PTEADPT1` magic + `(dst_page, src_page)` u32 pairs (`libpte_mmu.c:13-26`;
mode 0 = remap dst→src, mode 1 = swap both directions).

**Training** (`train_eval.py` pte lane, :408-526): Gumbel-STE straight-through over the
permutation logits with annealed tau/gumbel-scale, task NLL loss + KL-to-base regularization on
held-out general calibration passages (`lambda_kl`, :456-467) + a differentiable budget penalty on
`expected_active_edits` (ReLU excess over budget, :469-474); post-training `prune_to_budget` keeps
only the largest-margin edits and locks hard one-hot targets (`apply_pruned_edits`).

**Delivery** (`libpte_mmu.c:47-75` + `live_mmu_generate.py`): per entry,
`mmap(base + dst_page·4096, 4096, PROT_READ, MAP_FIXED | MAP_SHARED, fd, src_page·4096)` — the OS
page table routes the dst virtual page to the src physical page. The live proof binds the running
model's `gate_proj.weight` tensors ZERO-COPY to the mmap VA (`torch.frombuffer`, asserted
`data_ptr() == layer_va`, live_mmu_generate.py:88-103), so the forward reads directly through the
page tables and the remap changes what a live model reads — no reload, no copy. Base restore
(`pte_reset_base`) re-mmaps the whole range and is asserted **bit-exact** against the base logits
(`max_restore_diff == 0.0`, :175).

## Verified results (self-reported at the pin; provenance, never bars)

| Method | Adapter | SQL NLL | SQL exact | Math NLL | Math exact | Gen PPL Δ |
|---|---|---|---|---|---|---|
| Base | 0 KiB | 1.717 | 0.0% | 1.235 | 0.0% | — |
| Random PTE control | 32 KiB | 1.708 | 0.0% | 1.220 | 0.0% | +1.90% |
| LoRA rank-8 (same 8 layers) | 2,048 KiB | 0.0183 | 91.7% | 0.00004 | 100% | +0.52/−0.25% |
| PTE-TUNING | 18.0–22.8 KiB | 0.0308 | 83.3% | 0.00427 | 95.8% | +0.72/+0.60% |

- LoRA NLL gain recovered: 99.27% (SQL) / 99.66% (Math); ~2,919 swap pairs (5,838 page remaps).
- Live MMU (EPYC, 8 layers): attach 54.963 ms, hot-switch 38.244 ms, restore 23.522 ms bit-exact;
  single-layer C demo hot-switch 1.895 ms; GEMV latency ±0.4% vs base (zero added FLOPs).
- 3 processes over one backing: parent PSS 59.4 MB vs RSS 297 MB; children PSS 19.7 MB each
  (`Shared_Clean 98.5 MB`, `Private_Dirty 24 KB`) — the OS dedups the shared base for free.
- **Random-PTE control is the load-bearing datum for us: random relocations move NLL by −0.009
  (1.717→1.708) — the SELECTION carries all the value, not the permutation class.**

## Honest limits (their own, verified in-source)

1. **CUDA VMM granularity 2 MiB** (`cuda_vmm_probe.cu`, cuMemGetAllocationGranularity on RTX 3090)
   = 256 BF16 rows per granule vs CPU 4 KiB (512× finer) — **not a CUDA primitive**; CPU MMU only
   on current NVIDIA GPUs.
2. **VMA count**: thousands of per-page remaps grow `/proc/self/maps`; `vm.max_map_count` budget.
3. **Expressivity ceiling**: pure relocation cannot invent weight magnitudes outside the pretrained
   distribution — exact match trails LoRA (83.3% vs 91.7% SQL) and general PPL retains slightly
   worse (+0.72/+0.60% vs LoRA's +0.52/−0.25%).
4. Linux-proven only (smaps_rollup verification); macOS feasible-but-unproven (MAP_FIXED exists;
   no /proc smaps; VM-map fragmentation behavior unmeasured); Windows not attempted.

## The adapter overlay taxonomy — where this lands

riir-infer already owns two overlay classes; this source names the third:

| Class | Container | Edit primitive | Added FLOPs | New magnitudes |
|---|---|---|---|---|
| Deletion | riir-infer `adapter/mask_codec.rs` RIMSK (Issue 1208, LANDED) | keep/zero bits per row | 0 | 0 (zeros only) |
| Merge | katgpt-rs `surgical_read_patch.rs` (Issue 996) | `W[idx] += scale·b_i@a` rank-1 into selected rows | small apply cost | yes (rank-1 deltas) |
| **Recombination** | this source (`PTEADPT1`) | page-granular block splices — half-row/row-block RECOMBINATION (mode `swap` = relocation; default mode `remap` = dst←src overwrite) | **0** | per BYTE 0; per ROW-VECTOR yes (splices create new vectors) |

All three share the same laws: sparse per-row container, BLAKE3/SHA-bound to the base file,
apply-at-load (or at-remap), base bytes never modified, monotonic mount semantics available. The
recombination class is the most expressive of the three at the row-vector level (splices compose
new linear functionals from pretrained blocks) while remaining the cheapest to deliver (zero
added FLOPs — the OS does the splice).

## Delivery substrate in riir-infer (verified this session)

- `gguf_loader.rs` **is mmap zero-copy tensor access** (`GgufFile` holds `memmap2::Mmap`;
  `tensor_slice()` points directly into the mapping; the quant-resident primitives return packed
  blocks "straight to the GPU without ever materializing f32 host RAM") — a relocation overlay
  composes with the loader for every path that reads through the mmap. Paths that copy into owned
  buffers at load still work: the remap applies BEFORE the copy (load-time adapter, not live-swap).
- The live-hot-switch property (ms-scale, no reload) only reaches forwards that re-read the mmap —
  true for quant-resident loads, not for dequantized-buffer serving paths.
- Format alignment re-derivation per format: their BF16 case is a 4,096-ELEMENT row = 8,192 B =
  2 pages, and a 4-KiB page boundary SPLITS the row (the half-row splice depends on exactly that
  split). Our Bonsai PQ2_0 ternary g128 packing has a different page↔row mapping — any port
  re-derives the alignment per quant format, covering BLOCK SPLITS (where page boundaries cut
  rows/blocks), not just row counts. The splice-vs-permutation distinction is format-dependent:
  a format whose rows land whole in pages gives true row permutation; one whose pages cut rows
  gives splices (the in-tree permutation plumbing exists either way:
  `deltanet/rotation.rs::permute_gdn_v_grouped_inverse_inplace`, a FIXED structural permutation,
  same primitive family, different purpose).

## Lane mapping (per-family rows — the artifact requirement)

- **refine**: corpus greps run (`permut|row.?swap|page.?remap|MAP_FIXED|hot.?swap|overlay` over all
  domains, paginated; owners read): the hot-swap-without-recompute law is OWNED by ane
  `iosurface-variable-weights-mutable-without-recompile` (Batch 445/467 — the IOSurface variable-
  weights reference design, whose in-rule text already names adapter hot-swap); the OS-MMU page-remap
  arm is its natural face (count-neutral, staged-optional for the next ane window). No new rule: the
  fix-space is an OS-deployment architecture, not a per-file Rust pattern (serving-recipe class,
  corpus-MARGINAL by construction). Verdict: **not-transferable as a rule; 1 optional face.**
- **rethink**: ESC planes (escalating_backend/esc_voi/esc_audit) hold one serving posture per lane;
  no weight-variant switching surface. Verdict: **not-transferable.**
- **instinct**: A2 LaneSlot swaps whole artifacts; A7 lazy+LRU. PTE delivery applies only if
  per-lane variants were relocations of ONE base — our per-suite specialists are independently
  trained artifacts, so the premise fails today. Verdict: **conditional-not-transferable**; the PSS
  argument (shared-base physical pages across adapters) is reference intel for any future
  shared-base lane family.
- **reflex**: modelless engine, corpus-is-the-model, no weight surface. Verdict: **not-transferable.**
- **game (riir-ai LoRAHotSwap)**: per-NPC `LoraPair` registry (adapters/hot_swap.rs, papaya atomic
  swap) — IF persona adapters were relocation overlays over one frozen base, physical pages would
  share across ALL NPCs (the PSS demo is exactly that argument); expressivity is likely too weak
  for real behavior adaptation. Verdict: **reference-design line only.**
- **riir-infer (this note's home)**: the RECOMBINATION class joins the overlay taxonomy above;
  delivery substrate verified; platform limits recorded. **The lane's open candidate: a
  census-guided recombination (page-block) selector** (below).

## The modelless fusion candidate (recorded, never claimed)

Their selection is TRAINED (Gumbel-STE). Path 0 decomposition: the VALUE is (a) the representation
(page-granular recombination — modelless-compatible, it is pure data movement) and (b) the
delivery (page remap — modelless); only the SELECTION consumed gradient descent. Their own random
control proves selection carries everything — so a **deterministic, census-guided swap search** is
the natural modelless selector. ⚠ The interchangeability statistic must be taken PER PAGE-BLOCK
(per half-row at 8B BF16), not per row: the adapted functional is a splice of two half-row blocks,
so a block-level statistic (per-half-row norm/rank bands, block-interchangeability) is the right
census — our row-level lanes (sink_audit massive-activation census, state-weight-census rank
stratification, readout-screen per-band sharpness) do NOT map onto it directly and would be
re-taken per block, or the selector starts at a layout where pages hold whole row blocks (the
0.6B case, or a format whose packing aligns pages to blocks). Honest caveats: UNPROVEN — the
trained selector achieves 99%+ of LoRA's NLL gain and the random control sits at −0.009, so the
bar for any deterministic selector is real; this is a candidate with a natural proof path (a
small offline cell on one checkpoint, block-level census first), not a claim. No issue filed (no
serving consumer asks for recombination overlays today); re-open trigger = a consumer lane
appears.

## Path 0.5 disposition (training track)

The training recipe (Gumbel-STE group permutation + KL-to-base + budget penalty + margin-prune +
norm_diverse grouping) is commodity discrete-relaxation training — no optimizer/loss/schedule
innovation. No riir-train Plan filed: zero-GPU-hours estimate is cheap (Qwen3-8B-class, hours) but
the recipe only matters when a serving consumer wants permutation adapters for OUR checkpoints.
Redirect recorded here; re-opens with the consumer.

## Prior art

Two web-search rounds (LLM fine-tuning page-table / MMU-adapter vocabularies): no published prior
art found for the class (LoRA/adapter literature, mmap-loading practice, and MMU virtualization
surface as the nearest neighbors — none is the mechanism). The repo cites no paper for the
technique. Recorded as no-published-prior-art-found; never claimed as literature novelty (this is
a routing/lane-intel note, not a novelty gate).

## Caveats

- Single-squash-commit repo: no git archaeology; the pin is the tree only. Born 2026-12-16,
  395★ — fast-moving sibling experiments; re-clone + re-pin at any consumer lane's T0.
- All quality numbers self-reported on the author's own eval harness (two narrow synthetic tasks +
  one general-PPL probe); no independent replication. The recombination math is expressive in a
  way that dissolves the naive objection: the spliced functional rows are NEW vectors (left half
  of row a + right half of row b), not reordered old ones — which likely explains the 99%+ LoRA-NLL
  recovery far better than the KL regularizer does. "Zero new magnitudes" stays true per BYTE
  (every 4-KiB block is pretrained bytes) and is FALSE per row-vector. A consumer must accept both
  the byte-level ceiling and the unexplained robustness of the trained splices.
- The live proof is an in-process demo, not a serving engine (no KV cache, no batch, no
  concurrency beyond fork sharing).

## Recording

Research note (this file) + riir-refine queue lane-intel line, same session; verdict gate before
commit — delegated-owner session `69325bf3-f8a5-4b5b-8e4a-2136f1e22210` round 1 REVISE caught a
real mechanism misread (the 8B layout is a half-row SPLICE with independent left/right routing and
an added partial-output sum, not a whole-row permutation; the default `--mode remap` is
non-bijective dst←src overwrite while the headline adapters are swap mode) — all corrections
verified against the pin and applied. No plan, no batch, no issue. `.raw/weird-silicon` removed at
the recording commit per the .raw law. Re-open triggers: (a) a serving lane asks for
zero-added-FLOP adapters over a frozen checkpoint (then: macOS MAP_FIXED port cell + per-format
alignment re-derivation + the block-level-census-selector offline cell), (b) the ane face lands
and a second CPU-MMU instance appears.

## Provenance

Session: zed@m3, epoch 1797610000 (2026-12-19). Clone `.raw/weird-silicon` PIN
`063d4e43b0018a066648b13bc0c42a55a02f220c`, removed at the recording commit. Zero cargo, zero GPU.
Verdict gate: delegated-owner session `69325bf3-f8a5-4b5b-8e4a-2136f1e22210` — round 1 REVISE (the
half-row-splice mechanism correction + the remap/swap mode split + the per-block census caveat,
all verified at the pin and folded), round 2 AGREE (record = round 2).
