/* Relay-BP's variable kernels: the re-sync of a layer's touched variables, and
 * the memory term over all variables at the start of each relay iteration. One
 * variable per warp, VAR_WARPS warps per block. A frozen column (its channel
 * prior `prior_in` at the freeze threshold) stays at the pin. Under QUANT_STEP
 * (`quant.cuh`) a posterior and the memory term's bias are rounded to the
 * posterior word. */

/* The sums below run over a variable's whole padded edge row (the padding
 * indexes the messages' all-zero row). */

extern "C" __global__ void layered_var_resync_subset(
    const float* __restrict__ c2v,
    const int*   __restrict__ v2e,
    const float* __restrict__ prior,
    const int*   __restrict__ subset_idx,
    const float* __restrict__ prior_in,   // (n, B) channel prior, read for the frozen test
    const int B, const int n_layer, const int E, const int DV_unused,
    float* __restrict__ posterior
) {
    // With several warps per block the edge list is read from global memory,
    // not staged behind a __syncthreads that warps returning early would make
    // divergent (undefined). The arithmetic is bit-identical either way.
#if VAR_WARPS == 1
    int blk = blockIdx.x;
    if (blk >= n_layer) return;
    int v = subset_idx[blk];
    int tx = threadIdx.x;
    int b = blockIdx.y * BW + tx;

    extern __shared__ int sh_v2e[];
    #pragma unroll
    for (int i = 0; i < (DV_PAD + BW - 1) / BW; i++) {
        int kk = tx + i * BW;
        if (kk < DV_PAD) {
            sh_v2e[kk] = v2e[v * DV_PAD + kk];
        }
    }
    __syncthreads();

    if (b >= B) return;
#else
    int blk = blockIdx.x * blockDim.y + threadIdx.y;
    if (blk >= n_layer) return;
    int v = subset_idx[blk];
    int tx = threadIdx.x;
    int b = blockIdx.y * BW + tx;
    if (b >= B) return;
    const int* sh_v2e = v2e + (long long)v * DV_PAD;
#endif

    long long voff = (long long)v * B + b;
    if (FROZEN(prior_in[voff])) {
        posterior[voff] = LLR_MAX_C;
        return;
    }

    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < DV_PAD; k++) {
        sum += c2v[(long long)sh_v2e[k] * B + b];
    }
#ifdef QUANT_STEP
    float post = prior[voff] + sum;
    posterior[voff] = QUANT_POST(post);
#else
    posterior[voff] = prior[voff] + sum;
#endif
}

// Relay-BP's per-iteration memory term, over all variables:
//   bias = (1 - gamma[v]) * prior_in[v,b] + gamma[v] * M_prev[v,b]
extern "C" __global__ void memory_iter_init(
    const float* __restrict__ prior_in,   // Lambda0 (n, B)
    const float* __restrict__ M_prev,      // (n, B)
    const float* __restrict__ gamma,       // (n,)
    const float* __restrict__ c2v,         // (E+1, B)
    const int*   __restrict__ v2e,         // (n, DV_PAD)
    const int B, const int n, const int E,
    float* __restrict__ prior_out,         // (n, B)
    float* __restrict__ posterior          // (n, B)
) {
    int v = blockIdx.x * blockDim.y + threadIdx.y;
    int b = blockIdx.y * BW + threadIdx.x;
    if (b >= B || v >= n) return;
    long long off = (long long)v * B + b;
    float p0 = prior_in[off];

    if (FROZEN(p0)) {
        prior_out[off] = LLR_MAX_C;
        posterior[off] = LLR_MAX_C;
        return;
    }

    float g = gamma[v];
    float bias = MEMORY_BIAS(g, p0, M_prev[off]);
    float sum = 0.0f;
    const int* e = v2e + (long long)v * DV_PAD;
    #pragma unroll
    for (int k = 0; k < DV_PAD; k++) {
        sum += c2v[(long long)e[k] * B + b];
    }
#ifdef QUANT_STEP
    /* the memory term is a fixed-point product: rounded to the grid */
    bias = QUANT_POST(bias);
    float post = bias + sum;
    prior_out[off] = bias;
    posterior[off] = QUANT_POST(post);
#else
    prior_out[off] = bias;
    posterior[off] = bias + sum;
#endif
}
