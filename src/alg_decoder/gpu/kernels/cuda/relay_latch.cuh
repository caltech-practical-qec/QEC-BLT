/* Relay-BP's per-leg latch (`sources.RELAY_LATCH`), compiled only when
 * `latch_every > 0`: a lane's first syndrome-satisfying posterior of a leg is
 * copied aside (`latch_post_copy`), the lane is marked latched (`latch_flag`)
 * and runs on, and at the leg's end that posterior is put back
 * (`latch_restore`). */

extern "C" __global__ void latch_post_copy(
    const float* __restrict__ posterior,  // (n, B)
    const int* __restrict__ residual,     // (B,)
    const int* __restrict__ latched,      // (B,)
    const int B, const int n, const int rows,
    float* __restrict__ latch_post        // (n, B)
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
        latch_post[off] = posterior[off];
    }
}

extern "C" __global__ void latch_flag(
    const int* __restrict__ residual, int* __restrict__ latched, const int B
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < B && residual[b] == 0) latched[b] = 1;
}

extern "C" __global__ void latch_restore(
    const float* __restrict__ latch_post,  // (n, B)
    const int* __restrict__ latched,       // (B,)
    const int B, const int n, const int rows,
    float* __restrict__ posterior          // (n, B)
) {
    // a latched lane's posterior goes back to where it first converged
    long long b = (long long)blockIdx.y * blockDim.x + threadIdx.x;
    if (b >= B || !latched[b]) return;
    long long v0 = (long long)blockIdx.x * rows;
    long long v1 = v0 + rows < n ? v0 + rows : n;
    for (long long v = v0; v < v1; ++v) {
        long long off = v * B + b;
        posterior[off] = latch_post[off];
    }
}
