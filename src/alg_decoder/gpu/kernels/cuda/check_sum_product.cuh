/* The sum-product check update of a layer, in place (BP's first iterations
 * under the hybrid rule, or all of them under sum-product): the shape of
 * `check_min_sum.cuh`, in the log-tanh domain. Each warp sums its slice's
 * g = -log tanh(|v| / 2) and counts its signs; warp 0 sums the partials in
 * order; each edge's message is the others' sum taken back through -log tanh,
 * recomputing its own g (two passes: accumulate, then exclude).
 *
 * `offset_unused` keeps the min-sum kernel's argument list, so one launch site
 * serves both. A column at PIN_INF (`remove_frozen`) has g = 0: absent from the
 * check. */

/* the message rules (ladder_rules.h, shared with the CPU kernel) as device
 * functions, with the fast `__logf` */
#ifndef LADDER_INLINE
#define LADDER_INLINE    __device__ static __forceinline__
#define LADDER_FN        __device__ static
#define LADDER_FAST_LOGF __logf
#endif
#include "../../../cpu/kernels/ladder_rules.h"

extern "C" __global__ __launch_bounds__(BW * N_WARPS, CHECK_MIN_BLOCKS)
void sum_product_check_compute_inplace(
    const int*   __restrict__ c2e,
    const int*   __restrict__ c_neigh,
    const int*   __restrict__ check_order,
    const int*   __restrict__ c_degrees,
    const unsigned char* __restrict__ synd,
    const float alpha,
    const float offset_unused,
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
    float* part_sum_g     = (float*)(sh_nbr + DC_PAD);
    int*   part_count_neg = (int*)(part_sum_g + N_WARPS * BW);

    int total_threads = BW * N_WARPS;
    int linear_tid = wid * BW + tx;
    for (int i = linear_tid; i < dc_c; i += total_threads) {
        sh_c2e[i] = c2e[c * DC_PAD + i];
        sh_nbr[i] = c_neigh[c * DC_PAD + i];
    }
    __syncthreads();

    if (b >= B) return;
    int s_idx = synd[IDX(c) * B + b];

    /* pass 1: this slice's sum of g and its signs */
    float my_sum_g = 0.0f;
    unsigned long long my_signs_lo = 0ULL, my_signs_hi = 0ULL;
    int slice_idx = 0;
    for (int k = k_start; k < k_end; k++) {
        int e = sh_c2e[k];
        int v_idx = sh_nbr[k];
        float v = posterior[IDX(v_idx) * B + b] - c2v[IDX(e) * B + b];
        if (v < 0.0f) {
            if (slice_idx < 64) my_signs_lo |= (1ULL << slice_idx);
            else my_signs_hi |= (1ULL << (slice_idx - 64));
        }
        float av = fabsf(v);
        float g = sp_phi(av);
        if (av > 1e19f) g = 0.0f;     /* a PIN_INF column is absent */
        my_sum_g += g;
        slice_idx++;
    }
    int my_count_neg = __popcll(my_signs_lo) + __popcll(my_signs_hi);

    part_sum_g    [wid * BW + tx] = my_sum_g;
    part_count_neg[wid * BW + tx] = my_count_neg;
    __syncthreads();

    /* warp 0 sums the slices' partials, in order */
    if (wid == 0) {
        #pragma unroll
        for (int w = 1; w < N_WARPS; w++) {
            my_sum_g     += part_sum_g    [w * BW + tx];
            my_count_neg += part_count_neg[w * BW + tx];
        }
        part_sum_g    [tx] = my_sum_g;
        part_count_neg[tx] = my_count_neg;
    }
    __syncthreads();

    float total_sum_g = part_sum_g[tx];
    int   total_count_neg = part_count_neg[tx];

    /* the check's sign: its syndrome bit and every edge's sign */
    int parity = (total_count_neg + s_idx) & 1;
    float check_sign = (parity ? -1.0f : 1.0f);

    /* pass 2: each edge's message from the others' sum of g */
    int slice_idx2 = 0;
    for (int k = k_start; k < k_end; k++) {
        int e = sh_c2e[k];
        int v_idx = sh_nbr[k];
        float v = posterior[IDX(v_idx) * B + b] - c2v[IDX(e) * B + b];
        float av = fabsf(v);
        float g = sp_phi(av);
        if (av > 1e19f) g = 0.0f;     /* a PIN_INF column is absent */
        float mag_out = sp_phi(total_sum_g - g);

        unsigned long long sign_bits = (slice_idx2 < 64) ? my_signs_lo : my_signs_hi;
        int sign_shift = (slice_idx2 < 64) ? slice_idx2 : (slice_idx2 - 64);
        float sign_k = ((sign_bits >> sign_shift) & 1ULL) ? -1.0f : 1.0f;

        float new_msg = check_to_var(check_sign * sign_k, mag_out, alpha);
        c2v[IDX(e) * B + b] = new_msg;
        slice_idx2++;
    }
}
