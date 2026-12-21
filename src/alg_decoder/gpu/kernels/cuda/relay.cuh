/* Relay BP's base kernels, after `residual.cuh` in its base module
 * (`sources.RELAY_BASE`): each shot's correction weight, and the leg
 * selection that keeps, per shot, the lightest converged leg's posterior (or,
 * before any leg converged, the one with the fewest violated checks) and
 * freezes a shot once `stop_nconv` legs have converged (its quorum). */

// Per-shot correction weight: w[b] = sum_v (posterior[v,b] < 0) * chan_w[v].
extern "C" __global__ void compute_weight(
    const float* __restrict__ posterior,  // (n, B)
    const float* __restrict__ chan_w,      // (n,)  (channel_llr, all > 0)
    const int n, const int B,
    float* __restrict__ weight             // (B,)
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    float local = 0.0f;
    for (int v = tid; v < n; v += nthreads) {
        if (posterior[(long long)v * B + b] < 0.0f) local += chan_w[v];
    }
    extern __shared__ float sdata[];
    sdata[tid] = local;
    __syncthreads();
    for (int s = nthreads / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) weight[b] = sdata[0];
}

// ---- selection: leg-0 init ----
extern "C" __global__ void select_perb_init(
    const int* __restrict__ residual, const float* __restrict__ weight,
    const int B, const int stop_nconv,
    int* __restrict__ best_res, float* __restrict__ best_weight,
    int* __restrict__ n_conv, unsigned char* __restrict__ found
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int r = residual[b];
    bool conv = (r == 0);
    best_res[b] = r;
    int nc = conv ? 1 : 0;
    n_conv[b] = nc;
    best_weight[b] = conv ? weight[b] : 3.4e38f;
    found[b] = (nc >= stop_nconv) ? 1 : 0;
}

extern "C" __global__ void select_var_init(
    const float* __restrict__ posterior, const int n, const int B,
    float* __restrict__ best_post, float* __restrict__ current_post,
    unsigned char* __restrict__ corr
) {
    int v = blockIdx.x;
    int b = blockIdx.y * blockDim.x + threadIdx.x;
    if (b >= B || v >= n) return;
    long long off = (long long)v * B + b;
    float p = posterior[off];
    best_post[off]    = p;
    current_post[off] = p;
    corr[off] = (p < 0.0f) ? 1 : 0;
}

// Must run BEFORE select_perb_step in the same stream (intra-stream ordering).
extern "C" __global__ void select_var_step(
    const float* __restrict__ posterior,
    const int*   __restrict__ residual,
    const float* __restrict__ weight,
    const int*   __restrict__ best_res,
    const float* __restrict__ best_weight,
    const int*   __restrict__ n_conv,
    const unsigned char* __restrict__ found,
    const int stop_nconv, const int n, const int B,
    float* __restrict__ best_post,
    float* __restrict__ current_post,
    unsigned char* __restrict__ corr
) {
    int v = blockIdx.x;
    int b = blockIdx.y * blockDim.x + threadIdx.x;
    if (b >= B || v >= n) return;
    if (found[b]) return;            // frozen: no updates
    int r = residual[b];
    float w = weight[b];
    int nc = n_conv[b];
    bool conv = (r == 0);
    bool take_conv = conv && (w < best_weight[b]);
    bool take_nc   = (!conv) && (nc == 0) && (r < best_res[b]);
    long long off = (long long)v * B + b;
    float p = posterior[off];
    if (take_conv || take_nc) {
        best_post[off] = p;
        corr[off] = (p < 0.0f) ? 1 : 0;
    }
    int nc_after = nc + (conv ? 1 : 0);
    bool frozen_after = (nc_after >= stop_nconv);
    if (!frozen_after) current_post[off] = p;
}

// ---- selection: leg-N per-shot step (runs AFTER select_var_step) ----
extern "C" __global__ void select_perb_step(
    const int* __restrict__ residual, const float* __restrict__ weight,
    const int B, const int stop_nconv,
    int* __restrict__ best_res, float* __restrict__ best_weight,
    int* __restrict__ n_conv, unsigned char* __restrict__ found
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    if (found[b]) return;
    int r = residual[b];
    float w = weight[b];
    int nc = n_conv[b];
    bool conv = (r == 0);
    bool take_conv = conv && (w < best_weight[b]);
    bool take_nc   = (!conv) && (nc == 0) && (r < best_res[b]);
    if (take_conv) { best_weight[b] = w; best_res[b] = 0; }
    if (take_nc)   best_res[b] = r;
    if (conv) { nc += 1; n_conv[b] = nc; }
    found[b] = (nc >= stop_nconv) ? 1 : 0;
}
