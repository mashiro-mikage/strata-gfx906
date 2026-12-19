// gfx906 opt-in prefill: share packed expert weights and scales across
// four token rows in W1 and two in W2. The host provides same-expert
// quartets first, with S3 W2 and incomplete groups using the existing path.
#pragma once
#if defined(STRATA_USE_HIP)
namespace gfx906p {

struct PairWeight {
    int w0, w1;
    float scale;
};

template <int C>
__device__ __forceinline__ PairWeight load_weight(const uint8_t* base, int rows, int cols,
                                                   int row, int sb, int lane, const uint8_t* e8p) {
    if constexpr (C == DC_MX) {
        const uint32_t packed = *reinterpret_cast<const uint32_t*>(base + (size_t)row * (cols >> 1) + sb * 128 + lane * 4);
        const uint8_t* scales = base + (size_t)rows * (cols >> 1);
        const uint32_t e = scales[(size_t)row * (cols >> 5) + sb * 8 + (lane >> 2)];
        return {sm86q::mx4_i8(packed), sm86q::mx4_i8(packed >> 16),
                e == 255u ? 0.f : 0.5f * __uint_as_float(e << 23)};
    } else {
        SbRaw r;
        sb_load1(C, base, rows, cols, row, sb, lane, r);
        sb_load2(C, r, e8p);
        if constexpr (C == DC_S3) {
            const uint32_t i0 = (r.a & 255u) | ((r.b & 15u) << 8);
            const uint32_t i1 = ((r.a >> 8) & 255u) | ((r.b >> 4) << 8);
            return {sm86q::s3_i8_perm(i0), sm86q::s3_i8_perm(i1), 0.5f * r.eff};
        } else {
            // The E8P magnitude and sign-mask method is equivalent to
            // expanding signed bytes once and taking the signed dot4.
            const uint32_t sg = r.a >> 8;
            const uint32_t m0 = ((sg & 15u) * 0x00204081u & 0x01010101u) * 255u;
            const uint32_t m1 = (((sg >> 4) & 15u) * 0x00204081u & 0x01010101u) * 255u;
            return {__vsub4((int)(r.b ^ m0), (int)m0), __vsub4((int)(r.c ^ m1), (int)m1), r.eff};
        }
    }
}

__device__ __forceinline__ float dot16(const PairWeight& w, int2 hi, int2 lo) {
    const int h = __dp4a(w.w1, hi.y, __dp4a(w.w0, hi.x, 0));
    const int l = __dp4a(w.w1, lo.y, __dp4a(w.w0, lo.x, 0));
    return (float)(h * 256 + l) * w.scale;
}

template <int C, int PAIRS>
__device__ __forceinline__ void w1_rows(const ExpDesc& d, int r0, int lane,
                                        const int2 (&hi)[PAIRS][3], const int2 (&lo)[PAIRS][3],
                                        const float (&sc)[PAIRS][3], const uint8_t* e8p,
                                        float (&acc)[PAIRS][2]) {
    PairWeight w[2][3];
    #pragma unroll
    for (int row = 0; row < 2; ++row)
        #pragma unroll
        for (int sb = 0; sb < 3; ++sb)
            w[row][sb] = load_weight<C>(d.base, 4096, 768, r0 + row, sb, lane, e8p);
    #pragma unroll
    for (int row = 0; row < 2; ++row) {
        float a[PAIRS] = {};
        #pragma unroll
        for (int sb = 0; sb < 3; ++sb)
            #pragma unroll
            for (int j = 0; j < PAIRS; ++j)
                a[j] = fmaf(dot16(w[row][sb], hi[j][sb], lo[j][sb]), sc[j][sb], a[j]);
        #pragma unroll
        for (int j = 0; j < PAIRS; ++j) acc[j][row] = a[j];
    }
}

template <int PAIRS>
__global__ void __launch_bounds__(256) k_w1_pair(const ExpDesc* __restrict__ tab,
                                                 const int* __restrict__ ids, const int* __restrict__ pairs,
                                                 const __nv_bfloat16* __restrict__ z, const uint8_t* __restrict__ e8p,
                                                 int K10, float clamp_scale, int8_t* __restrict__ aq, float* __restrict__ asc) {
    constexpr int COLS = 768;
    __shared__ __align__(16) int8_t xq[PAIRS][COLS], xr[PAIRS][COLS];
    __shared__ float xsc[PAIRS][6];
    __shared__ __align__(16) float hs[PAIRS][128];
    int p[PAIRS];
    #pragma unroll
    for (int j = 0; j < PAIRS; ++j) p[j] = pairs[PAIRS * blockIdx.y + j];
    const ExpDesc d = tab[ids[p[0]]];
    if (!d.base) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int chunk = blockIdx.x;
    // Six logical warps quantize each token's 768 latents. All warps
    // finish staging before matrix multiplication begins.
    for (int q = warp; q < 6 * PAIRS; q += 8) {
        const int j = q / 6, s = q % 6;
        const __nv_bfloat16* in = z + (size_t)(p[j] / K10) * COLS + s * 128 + lane * 4;
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(in[i]);
        if (d.flags & 1) warp_fwht128(v, lane);
        float scale;
        uint32_t wh, wl;
        sm86q::quant128<true>(v, scale, wh, wl);
        *reinterpret_cast<uint32_t*>(xq[j] + s * 128 + lane * 4) = wh;
        *reinterpret_cast<uint32_t*>(xr[j] + s * 128 + lane * 4) = wl;
        if (lane == 0) xsc[j][s] = scale;
    }
    __syncthreads();
    int2 hi[PAIRS][3], lo[PAIRS][3];
    float sc[PAIRS][3];
    #pragma unroll
    for (int j = 0; j < PAIRS; ++j)
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            hi[j][s] = *reinterpret_cast<const int2*>(xq[j] + s * 256 + lane * 8);
            lo[j][s] = *reinterpret_cast<const int2*>(xr[j] + s * 256 + lane * 8);
            sc[j][s] = xsc[j][s * 2 + (lane >> 4)];
        }
    #pragma unroll 1
    for (int g = 0; g < 8; ++g) {
        const int r0 = chunk * 128 + warp * 16 + g * 2;
        float acc[PAIRS][2];
        if (d.c1 == DC_MX) w1_rows<DC_MX>(d, r0, lane, hi, lo, sc, e8p, acc);
        else if (d.c1 == DC_E8P) w1_rows<DC_E8P>(d, r0, lane, hi, lo, sc, e8p, acc);
        else w1_rows<DC_S3>(d, r0, lane, hi, lo, sc, e8p, acc);
        #pragma unroll
        for (int j = 0; j < PAIRS; ++j)
            #pragma unroll
            for (int row = 0; row < 2; ++row) {
                const float v = sm86q::warp_sum(acc[j][row]);
                if (lane == 0) hs[j][warp * 16 + g * 2 + row] = v;
            }
    }
    __syncthreads();
    if (warp < PAIRS) {
        const float4 hv = *reinterpret_cast<const float4*>(hs[warp] + lane * 4);
        float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale),
                      act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
        if (d.flags & 2) warp_fwht128(v, lane);
        float scale;
        uint32_t wh, wl;
        sm86q::quant128<true>(v, scale, wh, wl);
        int8_t* out = aq + (size_t)p[warp] * 8192;
        *reinterpret_cast<uint32_t*>(out + chunk * 128 + lane * 4) = wh;
        *reinterpret_cast<uint32_t*>(out + 4096 + chunk * 128 + lane * 4) = wl;
        if (lane == 0) asc[(size_t)p[warp] * 32 + chunk] = scale;
    }
}

// Four superblocks at a time, with both token activation planes resident in LDS.
template <int C, int COLS>
__device__ __forceinline__ void w2_step(const ExpDesc& d, int r0, int lane, int s0, int local0,
                                        const int8_t (&xq)[2][COLS], const int8_t (&xr)[2][COLS],
                                        const float (&xsc)[2][COLS / 128], const uint8_t* e8p,
                                        float (&acc)[2][2]) {
    const uint8_t* base = d.base + d.w2off;
    PairWeight w[2][4];
    #pragma unroll
    for (int row = 0; row < 2; ++row)
        #pragma unroll
        for (int s = 0; s < 4; ++s)
            w[row][s] = load_weight<C>(base, 768, 4096, r0 + row, s0 + s, lane, e8p);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int it = local0 + s;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int2 hi = *reinterpret_cast<const int2*>(xq[j] + it * 256 + lane * 8);
            const int2 lo = *reinterpret_cast<const int2*>(xr[j] + it * 256 + lane * 8);
            const float scale = xsc[j][it * 2 + (lane >> 4)];
            #pragma unroll
            for (int row = 0; row < 2; ++row)
                acc[j][row] = fmaf(dot16(w[row][s], hi, lo), scale, acc[j][row]);
        }
    }
}

template <int C>
__device__ __forceinline__ void w2_rows(const ExpDesc& d, int r0, int lane,
                                        const int8_t (&xq)[2][4096], const int8_t (&xr)[2][4096],
                                        const float (&xsc)[2][32], const uint8_t* e8p,
                                        float (&acc)[2][2]) {
    #pragma unroll 1
    for (int s0 = 0; s0 < 16; s0 += 4)
        w2_step<C>(d, r0, lane, s0, s0, xq, xr, xsc, e8p, acc);
}

__global__ void __launch_bounds__(256) k_w2_pair(const ExpDesc* __restrict__ tab,
                                                 const int* __restrict__ ids, const int* __restrict__ pairs,
                                                 const int8_t* __restrict__ aq, const float* __restrict__ asc,
                                                 const uint8_t* __restrict__ e8p, float* __restrict__ y) {
    __shared__ __align__(16) int8_t xq[2][4096], xr[2][4096];
    __shared__ float xsc[2][32];
    const int p[2] = {pairs[2 * blockIdx.y], pairs[2 * blockIdx.y + 1]};
    const ExpDesc d = tab[ids[p[0]]];
    if (!d.base) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * 16 + warp * 2;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int8_t* ap = aq + (size_t)p[j] * 8192;
        *reinterpret_cast<uint4*>(xq[j] + threadIdx.x * 16) = *reinterpret_cast<const uint4*>(ap + threadIdx.x * 16);
        *reinterpret_cast<uint4*>(xr[j] + threadIdx.x * 16) = *reinterpret_cast<const uint4*>(ap + 4096 + threadIdx.x * 16);
        if (threadIdx.x < 32) xsc[j][threadIdx.x] = asc[(size_t)p[j] * 32 + threadIdx.x];
    }
    __syncthreads();
    float acc[2][2] = {};
    if (d.c2 == DC_MX) w2_rows<DC_MX>(d, r0, lane, xq, xr, xsc, e8p, acc);
    else if (d.c2 == DC_E8P) w2_rows<DC_E8P>(d, r0, lane, xq, xr, xsc, e8p, acc);
    else w2_rows<DC_S3>(d, r0, lane, xq, xr, xsc, e8p, acc);
    #pragma unroll
    for (int j = 0; j < 2; ++j)
        #pragma unroll
        for (int row = 0; row < 2; ++row) {
            const float v = sm86q::warp_sum(acc[j][row]);
            if (lane == 0) y[(size_t)p[j] * 768 + r0 + row] = v;
        }
}

}  // namespace gfx906p
#endif
