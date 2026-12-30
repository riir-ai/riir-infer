# PULI_T1 GPU parity

Issue 1370 closed on the existing GPU evidence. The outstanding checkbox
asked for kernel parity. [Bench 1376](../.benchmarks/1376_i1365_t6_readjudication.md)
records that requirement as met on both devices. The
[original issue](https://github.com/riir-ai/riir-infer/blob/10aa7a22d8f41560fab7df2d17322f8ea0d202e5/.issues/1370_puli_t1_gpu_kernel_lane.md)
retains the device run IDs and corrections. Audit claim `48775fc0`.

- CUDA `0f8a85dd` fixed the reference scale applied to the oracle.
  Metal `c670af19` added the matching device gate.
- Compare output bits against the host mirror at the same reduction order.
  Also compare with an independent f64 dequantization reference using the
  scaled error bound of 1e-5. Agreement between decoders sharing a path
  cannot alone establish correctness.
- [Bench 1374](../.benchmarks/1374_i1370_puli_cuda_gemv_primitive_cell.md)
  covers the primitive redesign at `9c5f846c`, Metal quantization at
  `b46576c8` and CUDA quantization and buffer reuse at `d1239d83`.
  Both arms retain chunk size eight to preserve the same fold.

## Engine evidence and limits

[Bench 1390](../.benchmarks/1390_i1375_t3_cuda_engine_row.md) covers the
CUDA decode measurement. Issue 1375 T3 records the Metal decode result.
[Bench 1410](../.benchmarks/1410_i1379_t2_t3_wrap_parity_and_pp_rows.md)
covers the later prefill measurements at `2d713e99`. Kernel parity does
not establish model quality or authorize a league switch. Those decisions
belong to the engine and quality reviews.
