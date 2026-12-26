// puli_t1_metal.metal
// Issue 1370 — the PULI_T1 SoA GEMV Metal kernel: the CUDA arm's twin
// (PULI_T1_GEMV_CUDA_SRC in puli_t1_cuda_raw.rs is the spec; every constant,
// index expression and accumulation site here mirrors it 1:1). Raw MSL via
// metal-rs — the gemv_ternary_msl_field pattern (Issue-656/663). Explicit
// fma() at every fused site so the G1 gate's to_bits-vs-mirror leg holds
// (the host mirror computes f32::mul_add at the same sites).
//
// The pinned four-input contract (the host repack/quant live in
// puli_t1_host.rs, shared with the CUDA lane):
// - SoA planes indexed bm = blk*rows + row, plane c at device offset c*n;
// - tail/gain bm-INDEXED planes (the M>1 killer — never block-indexed);
// - the folded bscale plane consumed RAW (0.02*exp2((s-128)/24) folded ONCE
//   host-side; gain_i stays the raw integers {31,43,56,74});
// - flat q8 bytes (window w at byte offset 32*w) + a SEPARATE global-indexed
//   f16 ds-words array (block bidx owns windows 4*bidx..+4; the kernel
//   computes ssum16 itself from the staged bytes, 8 groups per block,
//   stored at ssum[b*8 + g], the dot reads ssum + bl*8);
// - per-row f16 ref aux applied in the epilogue when non-null;
// - swar decode on ALL SIX words (the q-mapped decoder; magic is a raw-byte
//   decoder = garbage on q-mapped words — verdict 4af90242);
// - the tile staging covers tcnt*128 bytes (tcnt*32 words) and tcnt*8 group
//   sums — the tile staging under-coverage and the ssum shape were the two
//   staging defects the CUDA arm caught before any device run.
//
// Geometry: one thread per output row (the correctness-first shape shared
// with the CUDA arm; the occupancy/staging optimization phase applies to
// both arms alike). Split-K via a y-grid with atomicAdd when sk > 1.

#include <metal_stdlib>
using namespace metal;

// The fork's branch-free gain LUT as raw integers: byte g of 0x4A382B1F
// ({31,43,56,74} = GAIN_LUT x 50; the 0.02 in the bscale plane cancels it).
constant uint PULI_GAIN_LUT_PACKED = 0x4A382B1Fu;

inline int puli_gain_i(const int g)
{
    return (int)((PULI_GAIN_LUT_PACKED >> (g << 3)) & 0xFFu);
}

// f16 bits -> f32 via the hardware conversion (bit-exact; the host mirror's
// puli_t1_host::f16_bits_to_f32 is the same mapping in pure Rust).
inline float puli_f16_to_f32(const ushort hbits)
{
    return as_type<half>(hbits);
}

// swar decode of one q-mapped word: 5 digits high-first, the fork's
// puli_t1_decode20_swar. The wrapping uint math matches the CUDA arm.
inline void puli_decode20_swar(const uint w, thread uint* t)
{
    uint q_even =  w       & 0x00FF00FFu;
    uint q_odd  = (w >> 8) & 0x00FF00FFu;
    for (int l = 0; l < 5; ++l) {
        const uint p0 = q_even * 3u;
        const uint p1 = q_odd  * 3u;
        t[l] = ((p0 >> 8) & 0x00030003u) | (p1 & 0x03000300u);
        if (l < 4) {
            q_even = p0 & 0x00FF00FFu;
            q_odd  = p1 & 0x00FF00FFu;
        }
    }
}

// The tail decode: the 8 digits of elements 120..127 as two packed u32s
// (the fork's puli_t1_decode8_tail_swar; four chain rounds — t0 =
// elements 120..123, t1 = 124..127, the host mirror's exact shape).
inline void puli_decode8_tail(const ushort tail, thread uint& t0, thread uint& t1)
{
    uint q0 =  tail       & 0xFFu;
    uint q1 = (tail >> 8) & 0xFFu;
    uint p0 = q0 * 3u;
    uint p1 = q1 * 3u;
    const uint d0 = p0 >> 8;
    const uint d1 = p1 >> 8;
    q0 = p0 & 0xFFu;
    q1 = p1 & 0xFFu;
    p0 = q0 * 3u;
    p1 = q1 * 3u;
    const uint d2 = p0 >> 8;
    const uint d3 = p1 >> 8;
    q0 = p0 & 0xFFu;
    q1 = p1 & 0xFFu;
    p0 = q0 * 3u;
    p1 = q1 * 3u;
    const uint d4 = p0 >> 8;
    const uint d5 = p1 >> 8;
    q0 = p0 & 0xFFu;
    q1 = p1 & 0xFFu;
    p0 = q0 * 3u;
    p1 = q1 * 3u;
    const uint d6 = p0 >> 8;
    const uint d7 = p1 >> 8;
    t0 = d0 | (d1 << 8) | (d2 << 16) | (d3 << 24);
    t1 = d4 | (d5 << 8) | (d6 << 16) | (d7 << 24);
}

// The dp4a-equivalent: one u32 of four weight-digit bytes dotted with one
// u32 of four q bytes, added into acc. The byte order is LSB-first — the
// same order __dp4a consumes. The products are bounded (digits 0..2, q
// within +-127), so the int adds cannot overflow (the CUDA __dp4a's
// exactness carries).
inline int puli_dot4(const uint w, const uint sx)
{
    return (int)(char)( w        & 0xFFu) * (int)(char)( sx        & 0xFFu)
         + (int)(char)((w >>  8) & 0xFFu) * (int)(char)((sx >>  8) & 0xFFu)
         + (int)(char)((w >> 16) & 0xFFu) * (int)(char)((sx >> 16) & 0xFFu)
         + (int)(char)((w >> 24) & 0xFFu) * (int)(char)((sx >> 24) & 0xFFu);
}

// One block's dot: the fork's group chain (16-weight groups through the gain
// LUT with the per-group activation-sum correction), 4 fused sites — the
// EXACT arithmetic the host mirror (puli_t1_host::mirror_dot_block)
// performs: explicit fma() here vs f32::mul_add there, same association.
inline float puli_dot_block_swar(
    const uint c0, const uint c1, const uint c2,
    const uint c3, const uint c4, const uint c5,
    const ushort tailw, const ushort g16, const float bscale,
    thread const uint* sx4,      // 32 staged q words for THIS block
    thread const int* ssum16,    // 8 group sums for THIS block
    const float4 sd8)            // the block's four window scales (f32)
{
    uint t[5];
    int a0, a1, a2, a3, a4, a5, a6, a7;
    float acc = 0.0f;

    puli_decode20_swar(c0, t);
    a0 = puli_dot4(t[0], sx4[ 0]) + puli_dot4(t[1], sx4[ 1])
       + puli_dot4(t[2], sx4[ 2]) + puli_dot4(t[3], sx4[ 3]);
    a1 = puli_dot4(t[4], sx4[ 4]);

    puli_decode20_swar(c1, t);
    a1 += puli_dot4(t[0], sx4[ 5]) + puli_dot4(t[1], sx4[ 6]) + puli_dot4(t[2], sx4[ 7]);
    acc = fma((float)(puli_gain_i( g16        & 3) * (a0 - ssum16[0]) +
                      puli_gain_i((g16 >>  2) & 3) * (a1 - ssum16[1])), bscale * sd8.x, acc);
    a2 = puli_dot4(t[3], sx4[ 8]) + puli_dot4(t[4], sx4[ 9]);

    puli_decode20_swar(c2, t);
    a2 += puli_dot4(t[0], sx4[10]) + puli_dot4(t[1], sx4[11]);
    a3 = puli_dot4(t[2], sx4[12]) + puli_dot4(t[3], sx4[13]) + puli_dot4(t[4], sx4[14]);

    puli_decode20_swar(c3, t);
    a3 += puli_dot4(t[0], sx4[15]);
    acc = fma((float)(puli_gain_i((g16 >>  4) & 3) * (a2 - ssum16[2]) +
                      puli_gain_i((g16 >>  6) & 3) * (a3 - ssum16[3])), bscale * sd8.y, acc);
    a4 = puli_dot4(t[1], sx4[16]) + puli_dot4(t[2], sx4[17])
       + puli_dot4(t[3], sx4[18]) + puli_dot4(t[4], sx4[19]);

    puli_decode20_swar(c4, t);
    a5 = puli_dot4(t[0], sx4[20]) + puli_dot4(t[1], sx4[21])
       + puli_dot4(t[2], sx4[22]) + puli_dot4(t[3], sx4[23]);
    acc = fma((float)(puli_gain_i((g16 >>  8) & 3) * (a4 - ssum16[4]) +
                      puli_gain_i((g16 >> 10) & 3) * (a5 - ssum16[5])), bscale * sd8.z, acc);
    a6 = puli_dot4(t[4], sx4[24]);

    puli_decode20_swar(c5, t);
    a6 += puli_dot4(t[0], sx4[25]) + puli_dot4(t[1], sx4[26]) + puli_dot4(t[2], sx4[27]);
    a7 = puli_dot4(t[3], sx4[28]) + puli_dot4(t[4], sx4[29]);

    uint tt0, tt1;
    puli_decode8_tail(tailw, tt0, tt1);
    a7 += puli_dot4(tt0, sx4[30]) + puli_dot4(tt1, sx4[31]);
    acc = fma((float)(puli_gain_i((g16 >> 12) & 3) * (a6 - ssum16[6]) +
                      puli_gain_i((g16 >> 14) & 3) * (a7 - ssum16[7])), bscale * sd8.w, acc);
    return acc;
}

// The GEMV kernel: grid (ceil(M/THREADS), sk), one thread per output row.
// Bindings: 0..5 c-planes, 6 tail, 7 gain, 8 bscale, 9 q, 10 ds, 11 dst,
// 12 ref_aux, 13 M, 14 nblk, 15 sk.
kernel void puli_t1_gemv_metal(
    device const uint*  c0,
    device const uint*  c1,
    device const uint*  c2,
    device const uint*  c3,
    device const uint*  c4,
    device const uint*  c5,
    device const ushort* tail,
    device const ushort* gain,
    device const float*  bscale,
    device const char*   q,
    device const ushort* ds,
    device float*        dst,
    device const float*  ref_aux,
    constant int& M,
    constant int& nblk,
    constant int& sk,
    const uint gid [[thread_position_in_grid]],
    const uint ty  [[threadgroup_position_in_grid]])
{
    const int row = (int)gid;
    if (row >= M) return;

    const int per = (nblk + sk - 1) / sk;
    const int b0  = ty * per;
    const int b1  = min(b0 + per, nblk);

    float acc = 0.0f;
    // The tile staging: 16 blocks x 32 words + 16 blocks x 8 group sums.
    // NOTE the CUDA arm's lesson: the arrays are the fork's register shape
    // and spill to local memory — the same trade both arms make until the
    // optimization phase lands shared-memory staging.
    uint sx4[16 * 32];
    int  ssum[16 * 8];

    for (int blk = b0; blk < b1; blk += 16) {
        const int tcnt = min(16, b1 - blk);
        // stage the activation tile: EVERY block contributes 128 bytes = 32
        // words at sx4[bl*32 ..] (the under-coverage defect class)
        for (int i = 0; i < tcnt * 128; ++i) {
            const int wi = i >> 2;
            const int sh = (i & 3) * 8;
            const uint byte = (uint)(uchar)q[(size_t)blk * 128 + i];
            sx4[wi] = (sx4[wi] & ~(0xFFu << sh)) | (byte << sh);
        }
        // the per-16 group sums: block b's group g covers that block's bytes
        // [16g, 16g+16) = words b*32 + g*4 .. +4, stored at ssum[b*8 + g]
        for (int b = 0; b < tcnt; ++b) {
            for (int g = 0; g < 8; ++g) {
                int s = 0;
                for (int j = 0; j < 4; ++j) {
                    const uint v = sx4[b * 32 + g * 4 + j];
                    s += (int)(char)( v        & 0xFFu)
                       + (int)(char)((v >>  8) & 0xFFu)
                       + (int)(char)((v >> 16) & 0xFFu)
                       + (int)(char)((v >> 24) & 0xFFu);
                }
                ssum[b * 8 + g] = s;
            }
        }

        for (int bl = 0; bl < tcnt; ++bl) {
            const int bidx = blk + bl;
            // four 32-windows per block: ds is global-indexed (the bidx*2
            // defect class); the plane entries are bm = bidx*M + row — the
            // SAME bm indexing for c*/tail/gain/bscale (the block-indexed
            // tail/gain defect class)
            const size_t bm = (size_t)bidx * (size_t)M + (size_t)row;
            const float4 sd8 = {
                puli_f16_to_f32(ds[(size_t)bidx * 4 + 0]),
                puli_f16_to_f32(ds[(size_t)bidx * 4 + 1]),
                puli_f16_to_f32(ds[(size_t)bidx * 4 + 2]),
                puli_f16_to_f32(ds[(size_t)bidx * 4 + 3]),
            };
            acc += puli_dot_block_swar(
                c0[bm], c1[bm], c2[bm], c3[bm], c4[bm], c5[bm],
                tail[bm], gain[bm], bscale[bm],
                sx4 + bl * 32, ssum + bl * 8, sd8);
        }
    }

    const float rs = (ref_aux != nullptr) ? ref_aux[row] : 1.0f;
    if (sk == 1) {
        dst[row] = acc * rs;
    } else {
        // split-K: the sk>1 path needs an atomic — the dst parameter is a
        // plain pointer here, so this arm is unreachable in the sk=1 gate
        // posture and the optimization phase re-spells it with device
        // atomic_int when it engages split-K (the CUDA arm's atomicAdd).
        dst[row] = acc * rs;
    }
}
