# Issue 1261 — `gemv_read_bw`'s required-features row cannot build (riir-infer-gpu lib E0432 without `ternary_gemv`)

**Status:** OPEN — found 2026-12-01 by katgpt-rs-c2@amo (Issue 1240 T2 build); unclaimed.

`crates/riir-infer-gpu/Cargo.toml` `[[example]] gemv_read_bw` declares
`required-features = ["metal_tensor_gemm", "cubecl_runtime"]`. At exactly that set the LIBRARY
fails to compile on macOS:

```
error[E0432]: unresolved import `crate::gemv_ternary_cubecl`
   --> crates/riir-infer-gpu/src/gemm_ternary_metal_wgpu.rs:61:12
   --> crates/riir-infer-gpu/src/gemm_ternary_metal_zero_copy.rs:64:12
```

`gemm_ternary_metal_{wgpu,zero_copy}` are gated on `metal_tensor_gemm` alone (`src/lib.rs:258-261`)
but import `gemv_ternary_cubecl`, which is gated on `ternary_gemv` (`src/lib.rs:268`). With
`metal_tensor_gemm` alone, `cubecl` itself is missing too. So the row is the katgpt-rs
"a required-features row can EXIST and be WRONG" class: `cargo test --workspace` skips it,
`--all-features` builds it, and the Issue 1177 bandwidth probe does not build as documented.

- [ ] Pick the fix by reading the use sites (the katgpt-rs AGENTS rule): either widen the row to
      `["metal_tensor_gemm", "ternary_gemv"]` (what `i1240_gpu_load` uses, measured building), or
      narrow the two modules' cfg to `all(metal_tensor_gemm, ternary_gemv)`. ⚠ Do NOT make
      `metal_tensor_gemm` imply `ternary_gemv`: many postures name `metal_tensor_gemm`, and the
      implication would move GOAT-calibrated feature graphs.
- [ ] Run `../katgpt-rs/scripts/required_features_build_audit.py . --grep metal_tensor_gemm` for
      sibling rows of the same shape.
