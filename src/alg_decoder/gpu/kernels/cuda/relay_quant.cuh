/* Fixed-point messages (`kernels/quant.py`): the priors' rounding, last in a
 * relay's per-graph module when it is built with a `MessageQuant`. */

/* Round every live prior of `prior_in` to the posterior word's grid, in
 * place: the priors the decoder is given, before a relay's first iteration,
 * and the ones the loss sweep has just written, after each sweep. A frozen
 * entry (at the freeze threshold) is a flag and stays; a live one stays below
 * the threshold (QUANT_LIVE_MAX), so rounding freezes nothing. One variable
 * per warp, as `memory_iter_init`. */
extern "C" __global__ void quant_prior_in(
    float* __restrict__ prior_in,   // (n, B)
    const int B, const int n
) {
    int v = blockIdx.x * blockDim.y + threadIdx.y;
    int b = blockIdx.y * BW + threadIdx.x;
    if (b >= B || v >= n) return;
    long long off = (long long)v * B + b;
    float p = prior_in[off];
    if (FROZEN(p)) return;
    prior_in[off] = QUANT_PRIOR(p);
}
