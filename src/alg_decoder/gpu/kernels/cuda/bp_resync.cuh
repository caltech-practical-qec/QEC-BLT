/* BP's variable re-sync: after a layer's check update, the posterior of each
 * variable the layer touched is its prior plus every incoming message. Two
 * launch layouts of the same arithmetic, chosen by the card
 * (`common.var_warps`): `_mw`, one variable per block, its edge row staged in
 * shared memory, several warps of shots per block; and `_vw`, one variable per
 * warp, several per block. A frozen column (prior at the freeze threshold)
 * stays at the pin LLR_MAX_C (PIN_INF under `remove_frozen`). */

/* The sums below run over a variable's whole padded edge row (the padding
 * indexes the messages' all-zero row). */

extern "C" __global__ void layered_var_resync_subset_mw(
    const float* __restrict__ c2v,
    const int*   __restrict__ v2e,
    const float* __restrict__ prior,
    const int*   __restrict__ subset_idx,
    const int B, const int n_layer, const int E, const int DV_unused,
    float* __restrict__ posterior
) {
    int blk = blockIdx.x;
    if (blk >= n_layer) return;
    int v = subset_idx[blk];
    int tx = threadIdx.x;
    int wy = threadIdx.y;
    int nwy = blockDim.y;
    int b = blockIdx.y * (BW * nwy) + wy * BW + tx;

    extern __shared__ int sh_v2e[];
    int linear_tid = wy * BW + tx;
    int total_threads = BW * nwy;
    #pragma unroll
    for (int i = linear_tid; i < DV_PAD; i += total_threads) {
        sh_v2e[i] = v2e[v * DV_PAD + i];
    }
    __syncthreads();

    if (b >= B) return;
    float p0 = prior[v * B + b];
    if (FROZEN(p0)) {
        posterior[v * B + b] = LLR_MAX_C;
        return;
    }
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < DV_PAD; k++) {
        sum += c2v[sh_v2e[k] * B + b];
    }
    posterior[v * B + b] = p0 + sum;
}

/* The same re-sync with one variable per warp, blockDim.y per block. The edge
 * row is read from global memory (a warp-wide broadcast), so no warp waits on
 * another. Bit-identical to `layered_var_resync_subset_mw`. */
extern "C" __global__ void layered_var_resync_subset_vw(
    const float* __restrict__ c2v,
    const int*   __restrict__ v2e,
    const float* __restrict__ prior,
    const int*   __restrict__ subset_idx,
    const int B, const int n_layer, const int E, const int DV_unused,
    float* __restrict__ posterior
) {
    int slot = blockIdx.x * blockDim.y + threadIdx.y;
    if (slot >= n_layer) return;
    int b = blockIdx.y * BW + threadIdx.x;
    if (b >= B) return;
    int v = subset_idx[slot];
    float p0 = prior[v * B + b];
    if (FROZEN(p0)) {
        posterior[v * B + b] = LLR_MAX_C;
        return;
    }
    const int* row = v2e + v * DV_PAD;
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < DV_PAD; k++) {
        sum += c2v[row[k] * B + b];
    }
    posterior[v * B + b] = p0 + sum;
}
