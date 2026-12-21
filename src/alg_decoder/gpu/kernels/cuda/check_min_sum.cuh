/* The min-sum check update of a layer, in place: every edge's check-to-variable
 * message of the layer's checks, from the posteriors less the edges' old
 * messages. Both GPU decoders compile it (BP with an offset, Relay-BP without).
 *
 * Shape: one check per block (`layer_start + blockIdx.x` in `check_order`),
 * shot `b` per lane, the check's edges split into N_WARPS contiguous slices,
 * one per warp. Each warp finds its slice's two smallest magnitudes, where the
 * smallest is, and its sign bits; warp 0 merges the partials in order
 * (w = 1..N_WARPS-1) through shared memory; every warp then writes its slice's
 * messages.
 *
 * Switches from `sources.header`: IDX (32- or 64-bit indexing), CHECK_OFFSET
 * (BP's offset), CHECK_UNROLL, CHECK_MIN_BLOCKS. Under QUANT_STEP (`quant.cuh`)
 * the value a check reads and the message it stores are rounded to the message
 * word.
 *
 * A slice of more than 128 edges would overflow the per-thread sign cache (two
 * 64-bit words); `common.check_sign_cache` refuses such a graph. */

/* the message rules (ladder_rules.h, shared with the CPU kernel) as device
 * functions, with the fast `__logf` */
#ifndef LADDER_INLINE
#define LADDER_INLINE    __device__ static __forceinline__
#define LADDER_FN        __device__ static
#define LADDER_FAST_LOGF __logf
#endif
#include "../../../cpu/kernels/ladder_rules.h"

extern "C" __global__ __launch_bounds__(BW * N_WARPS, CHECK_MIN_BLOCKS)
void layered_check_compute_inplace(
    const int*   __restrict__ c2e,
    const int*   __restrict__ c_neigh,
    const int*   __restrict__ check_order,
    const int*   __restrict__ c_degrees,
    const unsigned char* __restrict__ synd,
    const float alpha,
#if CHECK_OFFSET
    const float offset,
#endif
    const int B, const int m, const int n, const int E,
    const int layer_start,
    const float* __restrict__ posterior,
    float* __restrict__ c2v
) {
    /* this block's check, this lane's shot, this warp's slice of the edges */
    int c_pos = layer_start + blockIdx.x;
    if (c_pos >= m) return;
    int c = check_order[c_pos];
    int dc_c = c_degrees[c];

    int tx  = threadIdx.x;
    int wid = threadIdx.y;
    int b   = blockIdx.y * BW + tx;

    int k_start = (dc_c * wid) / N_WARPS;
    int k_end   = (dc_c * (wid + 1)) / N_WARPS;

    /* shared: the check's edge and neighbor rows, then the warps' partials */
    extern __shared__ unsigned char smem_raw[];
    int*   sh_c2e         = (int*)smem_raw;
    int*   sh_nbr         = sh_c2e + DC_PAD;
    float* part_min1      = (float*)(sh_nbr + DC_PAD);
    float* part_min2      = part_min1 + N_WARPS * BW;
    int*   part_argmin1   = (int*)(part_min2 + N_WARPS * BW);
    int*   part_count_neg = part_argmin1 + N_WARPS * BW;

    int total_threads = BW * N_WARPS;
    int linear_tid = wid * BW + tx;
    for (int i = linear_tid; i < dc_c; i += total_threads) {
        sh_c2e[i] = c2e[c * DC_PAD + i];
        sh_nbr[i] = c_neigh[c * DC_PAD + i];
    }
    __syncthreads();

    if (b >= B) return;
    int s_idx = synd[IDX(c) * B + b];

    /* pass 1: this slice's two smallest |v|, where the smallest is, its signs */
    float min1 = 1e30f, min2 = 1e30f;
    int argmin1 = -1;
    unsigned long long my_signs_lo = 0ULL, my_signs_hi = 0ULL;
    int slice_idx = 0;
    CHECK_UNROLL
    for (int k = k_start; k < k_end; k++) {
        int e = sh_c2e[k];
        int v_idx = sh_nbr[k];
        float v = posterior[IDX(v_idx) * B + b] - c2v[IDX(e) * B + b];
#ifdef QUANT_STEP
        v = QUANT_V2C(v);
#endif
        if (v < 0.0f) {
            if (slice_idx < 64) my_signs_lo |= (1ULL << slice_idx);
            else my_signs_hi |= (1ULL << (slice_idx - 64));
        }

        float av = fabsf(v);
        if (av < min1) { min2 = min1; min1 = av; argmin1 = k; }
        else if (av < min2) { min2 = av; }
        slice_idx++;
    }
    int count_neg = __popcll(my_signs_lo) + __popcll(my_signs_hi);

    part_min1     [wid * BW + tx] = min1;
    part_min2     [wid * BW + tx] = min2;
    part_argmin1  [wid * BW + tx] = argmin1;
    part_count_neg[wid * BW + tx] = count_neg;
    __syncthreads();

    /* warp 0 merges the slices' partials, in order; ties keep the lower edge */
    if (wid == 0) {
        #pragma unroll
        for (int w = 1; w < N_WARPS; w++) {
            float w_min1      = part_min1     [w * BW + tx];
            float w_min2      = part_min2     [w * BW + tx];
            int   w_argmin1   = part_argmin1  [w * BW + tx];
            int   w_count_neg = part_count_neg[w * BW + tx];
            count_neg += w_count_neg;
            if (w_min1 < min1) {
                float new_min2 = (min1 < w_min2) ? min1 : w_min2;
                min1 = w_min1; argmin1 = w_argmin1; min2 = new_min2;
            } else if (w_min1 == min1) {
                int new_argmin1 = (w_argmin1 < argmin1) ? w_argmin1 : argmin1;
                float new_min2 = (min2 < w_min2) ? min2 : w_min2;
                if (w_min1 < new_min2) new_min2 = w_min1;
                argmin1 = new_argmin1; min2 = new_min2;
            } else {
                float new_min2 = (min2 < w_min1) ? min2 : w_min1;
                min2 = new_min2;
            }
        }
        part_min1     [tx] = min1;
        part_min2     [tx] = min2;
        part_argmin1  [tx] = argmin1;
        part_count_neg[tx] = count_neg;
    }
    __syncthreads();

    min1      = part_min1     [tx];
    min2      = part_min2     [tx];
    argmin1   = part_argmin1  [tx];
    count_neg = part_count_neg[tx];

    /* the check's sign: its syndrome bit and every edge's sign */
    int parity = (count_neg + s_idx) & 1;
    float check_sign = (parity ? -1.0f : 1.0f);

    /* pass 2: each edge's message, the minimum over the others (less the
     * offset), with the check's sign times this edge's */
    int slice_idx2 = 0;
    CHECK_UNROLL
    for (int k = k_start; k < k_end; k++) {
        int e = sh_c2e[k];
        float min_excl = (k == argmin1) ? min2 : min1;
        #if CHECK_OFFSET
        min_excl = minsum_offset(min_excl, offset);
        #endif

        unsigned long long sign_bits = (slice_idx2 < 64) ? my_signs_lo : my_signs_hi;
        int sign_shift = (slice_idx2 < 64) ? slice_idx2 : (slice_idx2 - 64);
        float sign_k = ((sign_bits >> sign_shift) & 1ULL) ? -1.0f : 1.0f;

        float new_msg = check_to_var(check_sign * sign_k, min_excl, alpha);
#ifdef QUANT_STEP
        new_msg = QUANT_MSG(new_msg);
#endif
        c2v[IDX(e) * B + b] = new_msg;
        slice_idx2++;
    }
}
