// puli_forward_metal.metal
// Issue 1375 — the passes around the weight reads of the Loyal Puli decode
// forward: the Metal twin of FORWARD_CUDA_SRC in puli_forward_cuda.rs, pass
// for pass. Compiled after puli_t1_metal.metal, whose Record, ActBlock, Shape
// and ordered chunk fold it uses, with fast math off.
//
// Every aux `ref` buffer is bound: all ones where the file has none.

constant uint WIDTH = 128;

// Row `row` of a finished weight read: chunk partials ascending, then ref.
inline float fold_row(device const float* partial, device const float* ref_aux,
                      constant Shape& shape, const uint row)
{
    const uint chunks = (shape.nblk + CHUNK_BLOCKS - 1) / CHUNK_BLOCKS;
    float total = 0.0f;
    for (uint c = 0; c < chunks; ++c) total += partial[(size_t)c * shape.rows + row];
    return total * ref_aux[row];
}

// Sum / max over each 128 threads (four simdgroups) of the threadgroup, the
// same on all of them. scratch: four floats per 128 threads.
inline float group_sum(float v, threadgroup float* scratch, const uint sg, const uint lane)
{
    threadgroup float* g = scratch + (sg & ~3u);
    v = simd_sum(v);
    if (lane == 0) g[sg & 3] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = g[0] + g[1] + g[2] + g[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return v;
}

inline float group_max(float v, threadgroup float* scratch, const uint sg, const uint lane)
{
    threadgroup float* g = scratch + (sg & ~3u);
    v = simd_max(v);
    if (lane == 0) g[sg & 3] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = max(max(g[0], g[1]), max(g[2], g[3]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return v;
}

inline float sigmoid(const float x) { return 1.0f / (1.0f + exp(-x)); }

// A matrix's input from sign * src in v, for one 512-chunk: v = H v, then the
// Q8 activation blocks act[0..4] (the arithmetic of puli_t1_quantize). W
// threads per group; h0 is the magnitude of every Hadamard entry.
template <uint W>
inline void transform_quantize(device ActBlock* act, const float h0,
                               threadgroup float* v, threadgroup float* peak,
                               threadgroup int* sums, const uint t)
{
    // Walsh-Hadamard in natural order: H[i][j] = h0 * (-1)^popcount(i & j).
    for (uint s = 0; s < 9; ++s) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = t; b < 256; b += W) {
            const uint lo = ((b >> s) << (s + 1)) | (b & ((1u << s) - 1));
            const uint hi = lo | (1u << s);
            const float x = v[lo], y = v[hi];
            v[lo] = x + y;
            v[hi] = x - y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Eight threads per 32-window, one 4-element word each.
    const bool on = t < 128;
    float4 e = float4(0.0f);
    if (on) {
        e = float4(v[t * 4], v[t * 4 + 1], v[t * 4 + 2], v[t * 4 + 3]) * h0;
        const float4 m = fabs(e);
        peak[t] = max(max(m.x, m.y), max(m.z, m.w));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device ActBlock& out = act[(t & 127) >> 5];
    const uint w = t & 31;
    if (on) {
        float m = 0.0f;
        for (uint i = 0; i < 8; ++i) m = max(m, peak[(t & ~7u) + i]);
        float d = (float)half(m / 127.0f);
        if (d == 0.0f) d = 1.0f;
        const short4 q = short4(clamp(round(e / d), -127.0f, 127.0f));
        out.q[w] = q.xzyw;
        if ((w & 7) == 0) out.d[w >> 3] = d;
        sums[t] = (int)q.x + (int)q.y + (int)q.z + (int)q.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (on && (w & 3) == 0) {
        out.ssum[w >> 2] = (short)(sums[t] + sums[t + 1] + sums[t + 2] + sums[t + 3]);
    }
}

// ggml block_q4_1, column-major like Record.
struct Q41Record {
    uint scale_offset; // f16 bits, offset high
    uint n[4];
};

// The Q4_1 twin of puli_t1_gemv_partial; mirror_q4_1_row's arithmetic.
kernel void puli_q4_1_partial(
    device const Q41Record* w       [[buffer(0)]],
    device const ActBlock*  act     [[buffer(1)]],
    device float*           partial [[buffer(2)]],
    constant Shape&         shape   [[buffer(3)]],
    const uint2 gid [[thread_position_in_grid]])
{
    const uint b0 = gid.y * CHUNK_BLOCKS;
    const uint b1 = min(b0 + CHUNK_BLOCKS, shape.nblk);
    float acc = 0.0f;
    for (uint win = b0 * 4; win < b1 * 4; ++win) {
        device const ActBlock& ab = act[win >> 2];
        const uint at = win & 3u;
        const Q41Record rec = w[(size_t)win * shape.rows + gid.x];
        short2 lo = short2(0), hi = short2(0); // 8 x 15 x 127 per lane
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint n = rec.n[i];
            const short4 xl = ab.q[at * 8 + i];     // elements (0, 2, 1, 3)
            const short4 xh = ab.q[at * 8 + 4 + i];
            lo += as_type<short2>( n        & 0x000F000Fu) * xl.xy
                + as_type<short2>((n >>  8) & 0x000F000Fu) * xl.zw;
            hi += as_type<short2>((n >>  4) & 0x000F000Fu) * xh.xy
                + as_type<short2>((n >> 12) & 0x000F000Fu) * xh.zw;
        }
        const int dot = (int)lo.x + (int)lo.y + (int)hi.x + (int)hi.y;
        const int sum = (int)ab.ssum[at * 2] + (int)ab.ssum[at * 2 + 1];
        const float2 so = float2(as_type<half2>(rec.scale_offset));
        acc = fma(fma(so.x, (float)dot, so.y * (float)sum), ab.d[at], acc);
    }
    partial[(size_t)gid.y * shape.rows + gid.x] = acc;
}

struct Enter {
    float post_eps;
    float eps;
    float h0;
    uint  n;
    uint  store; // this dispatch writes x_out
};

// puli_exit_sums (CUDA): y into dst, and (y^2, x g y, (g y)^2, x^2) summed
// per threadgroup, g the post norm's gamma.
kernel void puli_exit_sums(
    device const float* partial [[buffer(0)]],
    device const float* ref_aux [[buffer(1)]],
    constant Shape&     shape   [[buffer(2)]],
    device const float* gamma   [[buffer(3)]],
    device const float* x       [[buffer(4)]],
    device float*       dst     [[buffer(5)]],
    device float4*      sums    [[buffer(6)]],
    threadgroup float4* scratch [[threadgroup(0)]],
    const uint tg   [[threadgroup_position_in_grid]],
    const uint t    [[thread_index_in_threadgroup]],
    const uint sg   [[simdgroup_index_in_threadgroup]],
    const uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tg * WIDTH + t;
    const float y = fold_row(partial, ref_aux, shape, row);
    dst[row] = y;
    const float gy = gamma[row] * y;
    const float4 s = simd_sum(float4(y * y, x[row] * gy, gy * gy, x[row] * x[row]));
    if (lane == 0) scratch[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) sums[tg] = scratch[0] + scratch[1] + scratch[2] + scratch[3];
}

// puli_enter (CUDA), one matrix per dispatch: closes the previous block onto
// the residual stream and prepares this matrix's input from it.
kernel void puli_enter(
    device const float*  x          [[buffer(0)]],
    device const float*  y          [[buffer(1)]],
    device const float*  post_gamma [[buffer(2)]],
    device const float4* sums       [[buffer(3)]],
    device const float*  gamma      [[buffer(4)]],
    device const float*  sign       [[buffer(5)]],
    device ActBlock*     act        [[buffer(6)]],
    device float*        x_out      [[buffer(7)]],
    constant Enter&      p          [[buffer(8)]],
    threadgroup float* v          [[threadgroup(0)]],
    threadgroup float* peak       [[threadgroup(1)]],
    threadgroup int*   group_sums [[threadgroup(2)]],
    const uint tg [[threadgroup_position_in_grid]],
    const uint t  [[thread_index_in_threadgroup]])
{
    float4 s = float4(0.0f);
    for (uint i = 0; i < p.n / WIDTH; ++i) s += sums[i];
    const float n = (float)p.n;
    const float ms = s.x / n;
    const float inv = 1.0f / sqrt(ms + p.post_eps);
    const float a = inv / sqrt(ms * inv * inv + p.post_eps);
    const float norm = 1.0f / sqrt((s.w + 2.0f * a * s.y + a * a * s.z) / n + p.eps);
    for (uint i = t; i < 512; i += WIDTH) {
        const uint at = tg * 512 + i;
        const float r = x[at] + a * (post_gamma[at] * y[at]);
        if (p.store != 0) x_out[at] = r;
        v[i] = r * (norm * gamma[at]) * sign[at];
    }
    transform_quantize<WIDTH>(act + tg * 4, p.h0, v, peak, group_sums, t);
}

// ffn_down's input: silu(gate) * up.
kernel void puli_glu(
    device const float* gate_partial [[buffer(0)]],
    device const float* gate_ref     [[buffer(1)]],
    device const float* up_partial   [[buffer(2)]],
    device const float* up_ref       [[buffer(3)]],
    constant Shape&     shape        [[buffer(4)]],
    device const float* sign         [[buffer(5)]],
    device ActBlock*    act          [[buffer(6)]],
    constant float&     h0           [[buffer(7)]],
    threadgroup float* v          [[threadgroup(0)]],
    threadgroup float* peak       [[threadgroup(1)]],
    threadgroup int*   group_sums [[threadgroup(2)]],
    const uint tg [[threadgroup_position_in_grid]],
    const uint t  [[thread_index_in_threadgroup]])
{
    for (uint i = t; i < 512; i += WIDTH) {
        const uint at = tg * 512 + i;
        const float g = fold_row(gate_partial, gate_ref, shape, at);
        v[i] = g * sigmoid(g) * fold_row(up_partial, up_ref, shape, at) * sign[at];
    }
    transform_quantize<WIDTH>(act + tg * 4, h0, v, peak, group_sums, t);
}

struct Attention {
    uint  heads;
    uint  kv_heads;
    uint  capacity;
    uint  rope; // sliding-window layers rotate
    float eps;
    float h0;
};

// puli_attention (CUDA): four heads per 512-thread group, from the finished
// q, k, v, gate reads to attn_output's input. The group's first head stores
// the shared K/V row; this token's own row is used from registers.
kernel void puli_attention(
    device const float* q_partial [[buffer(0)]],
    device const float* q_ref     [[buffer(1)]],
    device const float* k_partial [[buffer(2)]],
    device const float* k_ref     [[buffer(3)]],
    device const float* v_partial [[buffer(4)]],
    device const float* v_ref     [[buffer(5)]],
    device const float* g_partial [[buffer(6)]],
    device const float* g_ref     [[buffer(7)]],
    constant Shape&     q_shape   [[buffer(8)]],
    constant Shape&     kv_shape  [[buffer(9)]],
    device const float* q_norm    [[buffer(10)]],
    device const float* k_norm    [[buffer(11)]],
    device const float* rope      [[buffer(12)]],
    device const uint&  pos       [[buffer(13)]],
    device half*        cache_k   [[buffer(14)]],
    device half*        cache_v   [[buffer(15)]],
    device float*       scores    [[buffer(16)]],
    device const float* sign      [[buffer(17)]],
    device ActBlock*    act       [[buffer(18)]],
    constant Attention& p         [[buffer(19)]],
    threadgroup float* v          [[threadgroup(0)]],
    threadgroup float* peak       [[threadgroup(1)]],
    threadgroup int*   group_sums [[threadgroup(2)]],
    threadgroup float* scratch    [[threadgroup(3)]],
    const uint tg   [[threadgroup_position_in_grid]],
    const uint all  [[thread_index_in_threadgroup]],
    const uint sg   [[simdgroup_index_in_threadgroup]],
    const uint lane [[thread_index_in_simdgroup]])
{
    const uint t = all & 127;
    const uint head = tg * 4 + (all >> 7);
    const uint kv = head * p.kv_heads / p.heads;
    const uint row = head * WIDTH + t;
    const uint kv_row = kv * WIDTH + t;

    float q = fold_row(q_partial, q_ref, q_shape, row);
    float k = fold_row(k_partial, k_ref, kv_shape, kv_row);
    q *= q_norm[t] / sqrt(group_sum(q * q, scratch, sg, lane) / (float)WIDTH + p.eps);
    k *= k_norm[t] / sqrt(group_sum(k * k, scratch, sg, lane) / (float)WIDTH + p.eps);
    if (p.rope != 0) { // consecutive pairs; cos then sin, one per pair
        const float c = rope[t >> 1], s = rope[(WIDTH >> 1) + (t >> 1)];
        const float2 other = simd_shuffle(float2(q, k), (ushort)(lane ^ 1u));
        const float2 own = float2(q, k);
        const float2 r = (t & 1) != 0 ? other * s + own * c : own * c - other * s;
        q = r.x;
        k = r.y;
    }
    const half k16 = half(k);
    const half v16 = half(fold_row(v_partial, v_ref, kv_shape, kv_row));
    const uint n = min(pos + 1, p.capacity);
    const uint slot = pos % p.capacity;
    const size_t stride = p.kv_heads * WIDTH;
    if (kv * (p.heads / p.kv_heads) == head) {
        cache_k[slot * stride + kv_row] = k16;
        cache_v[slot * stride + kv_row] = v16;
    }

    // v holds the queries until the scores are done, the output after.
    v[all] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const float4* qs = (threadgroup const float4*)(v + (all & ~127u));
    device float* prob = scores + (size_t)head * p.capacity;
    const size_t off = kv * WIDTH;
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    // Reads go out in blocks: a thread that waits for each one spends the whole
    // pass on latency. This token's own rows may not have reached the cache
    // yet, so its score and value come from registers.
    const float own = group_sum(q * (float)k16, scratch, sg, lane) * scale;
    float top = own;
    for (uint s = t; s < n; s += WIDTH) {
        device const half4* key = (device const half4*)(cache_k + s * stride + off);
        float d = 0.0f;
        for (uint i = 0; i < WIDTH / 4; i += 8) {
            half4 w[8];
            for (uint j = 0; j < 8; ++j) w[j] = key[i + j];
            for (uint j = 0; j < 8; ++j) d += dot(qs[i + j], float4(w[j]));
        }
        d = s == slot ? own : d * scale;
        prob[s] = d;
        top = max(top, d);
    }
    top = group_max(top, scratch, sg, lane);
    float sum = 0.0f;
    for (uint s = t; s < n; s += WIDTH) {
        const float e = exp(prob[s] - top);
        prob[s] = e;
        sum += e;
    }
    sum = group_sum(sum, scratch, sg, lane);
    threadgroup_barrier(mem_flags::mem_device);

    device const half* val = cache_v + off + t;
    float acc = 0.0f;
    uint s = 0;
    for (; s + 16 <= n; s += 16) {
        float e[16];
        half x[16];
        for (uint j = 0; j < 16; ++j) {
            e[j] = prob[s + j];
            x[j] = val[(s + j) * stride];
        }
        for (uint j = 0; j < 16; ++j)
            acc = fma(e[j], (float)(s + j == slot ? v16 : x[j]), acc);
    }
    for (; s < n; ++s)
        acc = fma(prob[s], (float)(s == slot ? v16 : val[s * stride]), acc);
    v[all] = acc / sum * sigmoid(fold_row(g_partial, g_ref, q_shape, row)) * sign[row];
    transform_quantize<512>(act + tg * 4, p.h0, v, peak, group_sums, all);
}

struct Logits {
    float scale;
    float cap;
};

// Scaled, soft-capped logits; best[tg] = (value bits, index) of the group's
// first maximum.
kernel void puli_logits(
    device const float* partial [[buffer(0)]],
    device const float* ref_aux [[buffer(1)]],
    constant Shape&     shape   [[buffer(2)]],
    device float*       dst     [[buffer(3)]],
    device uint2*       best    [[buffer(4)]],
    constant Logits&    p       [[buffer(5)]],
    threadgroup float* scratch [[threadgroup(0)]],
    const uint tg   [[threadgroup_position_in_grid]],
    const uint t    [[thread_index_in_threadgroup]],
    const uint sg   [[simdgroup_index_in_threadgroup]],
    const uint lane [[thread_index_in_simdgroup]])
{
    const uint row = tg * WIDTH + t;
    float y = -INFINITY;
    if (row < shape.rows) {
        y = fold_row(partial, ref_aux, shape, row) * p.scale;
        if (p.cap > 0.0f) y = p.cap * tanh(y / p.cap);
        dst[row] = y;
    }
    const float top = group_max(y, scratch, sg, lane);
    // The lowest index holding the maximum (negated, so max finds it).
    const float at = group_max(y == top ? -(float)t : -INFINITY, scratch, sg, lane);
    if (t == 0) best[tg] = uint2(as_type<uint>(top), tg * WIDTH + (uint)-at);
}

// One thread: the first maximum over the groups.
kernel void puli_argmax(
    device const uint2* best  [[buffer(0)]],
    constant uint&      n     [[buffer(1)]],
    device uint*        token [[buffer(2)]])
{
    uint2 b = best[0];
    for (uint i = 1; i < n; ++i) {
        if (as_type<float>(best[i].x) > as_type<float>(b.x)) b = best[i];
    }
    *token = b.y;
}
