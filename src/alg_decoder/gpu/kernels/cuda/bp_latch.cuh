/* BP's latch (`sources.BP_LATCH`), compiled only when `latch_every > 0`: a
 * lane's first syndrome-satisfying hard decision is copied aside
 * (`latch_copy`), the lane is marked latched (`latch_flag`), and after the last
 * iteration a latched lane returns that correction as converged
 * (`latch_merge`). */

extern "C" __global__ void latch_copy(
    const float* __restrict__ posterior,  // (n, B)
    const int* __restrict__ residual,     // (B,)
    const int* __restrict__ latched,      // (B,)
    const int B, const int n, const int rows,
    unsigned char* __restrict__ latch_corr  // (n, B)
) {
    // A block is `rows` mechanisms of one warp's lanes (`common.LATCH_ROWS`),
    // so nearly every block ends on the lane test.
    long long b = (long long)blockIdx.y * blockDim.x + threadIdx.x;
    if (b >= B) return;
    if (residual[b] != 0 || latched[b]) return;
    long long v0 = (long long)blockIdx.x * rows;
    long long v1 = v0 + rows < n ? v0 + rows : n;
    for (long long v = v0; v < v1; ++v) {
        long long off = v * B + b;
        latch_corr[off] = (posterior[off] < 0.0f) ? 1 : 0;
    }
}

extern "C" __global__ void latch_flag(
    const int* __restrict__ residual, int* __restrict__ latched, const int B
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < B && residual[b] == 0) latched[b] = 1;
}

extern "C" __global__ void latch_merge(
    const unsigned char* __restrict__ latch_corr,  // (n, B)
    const int* __restrict__ latched,               // (B,)
    const int B, const int n, const int rows,
    unsigned char* __restrict__ correction,        // (n, B)
    int* __restrict__ residual                     // (B,)
) {
    // a latched lane returns its latched correction, converged
    long long b = (long long)blockIdx.y * blockDim.x + threadIdx.x;
    if (b >= B || !latched[b]) return;
    long long v0 = (long long)blockIdx.x * rows;
    long long v1 = v0 + rows < n ? v0 + rows : n;
    for (long long v = v0; v < v1; ++v) {
        long long off = v * B + b;
        correction[off] = latch_corr[off];
    }
    if (v0 == 0) residual[b] = 0;
}
