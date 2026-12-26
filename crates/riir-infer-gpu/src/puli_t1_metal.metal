// puli_t1_metal.metal
// Issue 1370 — the PULI_T1 GEMV Metal kernels. The arithmetic is the CUDA
// arm's (PULI_T1_GEMV_CUDA_SRC) and the host mirror's
// (puli_t1_host::mirror_gemv_row): the same integer group chain, the same
// four fused sites per block, the same fold order. Only the data movement
// differs, and none of it touches a rounding site:
//
// - one packed 32-byte record per weight block (PuliT1Record), column-major
//   (blk*rows + row), so neighbouring threads share a cache line;
// - the activation block (PuliT1ActBlock) carries the row-independent work:
//   i16-widened quants, group sums, f32 window scales. It is read in place,
//   never staged into thread memory;
// - one row per thread. Sharing an activation load across 2/4/8 rows per
//   thread measured 1.7x/1.9x/3.0x SLOWER (bench 1374): register pressure
//   costs more occupancy than the loads cost bandwidth;
// - split-K is deterministic: pass 1 writes one partial per (chunk, row),
//   pass 2 folds the partials in ascending chunk order. No atomics.
//
// swar is the only valid decoder of the q-mapped words (verdict 4af90242).
// Compiled with fast math OFF: the fold order is the parity contract.
//
// CHUNK_BLOCKS is prepended by the driver.

#include <metal_stdlib>
using namespace metal;

struct Record {
    uint   c[6];
    ushort tail;
    ushort gain;
    float  bscale;
};

struct ActBlock {
    short4 q[32];  // each word's elements in (0, 2, 1, 3) order
    short ssum[8]; // per-16 group sums
    float d[4];    // per-32 window scales
};

// Pass 0, one thread per block: f32 activations -> ActBlock, bit-equal to the
// host quantizer (quantize_activations_q8_1 + PuliT1ActBlock::from_flat).
// With fast math off, f32 division is correctly rounded, float -> half is
// round-to-nearest-even and round() is half-away: the host's three rules.
kernel void puli_t1_quantize(
    device const float* x   [[buffer(0)]],
    device ActBlock*    act [[buffer(1)]],
    const uint blk [[thread_position_in_grid]])
{
    device const float* xb = x + (size_t)blk * 128;
    device ActBlock& out = act[blk];
    for (int w = 0; w < 4; ++w) {
        float absmax = 0.0f;
        for (int i = 0; i < 32; ++i) absmax = max(absmax, fabs(xb[w * 32 + i]));
        float d = (float)half(absmax / 127.0f);
        if (d == 0.0f) d = 1.0f; // a zero (or sub-f16) window
        out.d[w] = d;
        for (int g = 0; g < 2; ++g) {
            int sum = 0;
            for (int j = 0; j < 4; ++j) {
                const int wi = w * 8 + g * 4 + j;
                const float4 v = float4(xb[wi * 4], xb[wi * 4 + 2],
                                        xb[wi * 4 + 1], xb[wi * 4 + 3]);
                const short4 q = short4(clamp(round(v / d), -127.0f, 127.0f));
                out.q[wi] = q;
                sum += q.x + q.y + q.z + q.w;
            }
            out.ssum[w * 2 + g] = (short)sum;
        }
    }
}

struct Shape {
    uint rows;
    uint nblk;
    uint has_ref;
};

// {31,43,56,74} = the float gain LUT x 50; bscale carries the 0.02.
inline int gain_i(const uint g16, const int g)
{
    return (int)((0x4A382B1Fu >> (((g16 >> (2 * g)) & 3u) << 3)) & 0xFFu);
}

// Close group g for one row: even groups park the scaled integer, odd groups
// add theirs and take the fused step (two 16-groups share one 32-window).
inline void close_group(const int g, const uint g16, const float bscale,
                        const short2 a, const short ssum, const float d,
                        thread int& pair, thread float& acc)
{
    const int v = gain_i(g16, g) * ((int)a.x + (int)a.y - (int)ssum);
    if ((g & 1) == 0) {
        pair = v;
    } else {
        acc = fma((float)(pair + v), bscale * d, acc);
    }
}

kernel void puli_t1_gemv_partial(
    device const Record*   w       [[buffer(0)]],
    device const ActBlock* act     [[buffer(1)]],
    device float*          partial [[buffer(2)]],
    constant Shape&        shape   [[buffer(3)]],
    const uint2 gid [[thread_position_in_grid]])
{
    const uint b0 = gid.y * CHUNK_BLOCKS;
    const uint b1 = min(b0 + CHUNK_BLOCKS, shape.nblk);

    float total = 0.0f;
    for (uint blk = b0; blk < b1; ++blk) {
        device const ActBlock& ab = act[blk];
        const Record rec = w[(size_t)blk * shape.rows + gid.x];
        short2 a = short2(0);
        int    pair = 0;
        float  acc = 0.0f;

        #pragma unroll
        for (int c = 0; c < 6; ++c) {
            uint qe =  rec.c[c]       & 0x00FF00FFu;
            uint qo = (rec.c[c] >> 8) & 0x00FF00FFu;
            #pragma unroll
            for (int l = 0; l < 5; ++l) {
                const int wi = 5 * c + l;
                const short2 xe = ab.q[wi].xy; // elements 0, 2 of the word
                const short2 xo = ab.q[wi].zw; // elements 1, 3
                // digits 0..2, |q| <= 127, 16 per group: fits short
                const uint p0 = qe * 3u;
                const uint p1 = qo * 3u;
                a += as_type<short2>((p0 >> 8) & 0x00030003u) * xe
                   + as_type<short2>((p1 >> 8) & 0x00030003u) * xo;
                qe = p0 & 0x00FF00FFu;
                qo = p1 & 0x00FF00FFu;
                if ((wi & 3) == 3) {
                    const int g = wi >> 2;
                    close_group(g, rec.gain, rec.bscale, a, ab.ssum[g],
                                ab.d[g >> 1], pair, acc);
                    a = short2(0);
                }
            }
        }

        // elements 120..127: byte 0 carries the even ones, byte 1 the odd
        uint qt = ((uint)rec.tail | ((uint)rec.tail << 8)) & 0x00FF00FFu;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const short4 x = ab.q[30 + (l >> 1)];
            const short2 xs = ((l & 1) == 0) ? x.xz : x.yw;
            const uint p = qt * 3u;
            a += as_type<short2>((p >> 8) & 0x00030003u) * xs;
            qt = p & 0x00FF00FFu;
        }
        close_group(7, rec.gain, rec.bscale, a, ab.ssum[7], ab.d[3], pair, acc);
        total += acc;
    }
    partial[(size_t)gid.y * shape.rows + gid.x] = total;
}

kernel void puli_t1_gemv_fold(
    device const float* partial [[buffer(0)]],
    device const float* ref_aux [[buffer(1)]],
    device float*       dst     [[buffer(2)]],
    constant Shape&     shape   [[buffer(3)]],
    const uint row [[thread_position_in_grid]])
{
    const uint chunks = (shape.nblk + CHUNK_BLOCKS - 1) / CHUNK_BLOCKS;
    float total = 0.0f;
    for (uint c = 0; c < chunks; ++c) {
        total += partial[(size_t)c * shape.rows + row];
    }
    dst[row] = shape.has_ref != 0 ? total * ref_aux[row] : total;
}
