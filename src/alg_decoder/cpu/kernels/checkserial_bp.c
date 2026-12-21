/*
 * checkserial_bp.c: check-serial ("layered") min-sum BP decoder (float32).
 *
 * Compile together with every other .c of this directory (this file alone links
 * a library that fails at the first ladder call).
 *
 * Entry points: checkserial_bp_decode_fast (plain BP), checkserial_relay_mem_decode
 * (the mem relay), checkserial_ladder_decode (BP with the ladder sweep) and
 * checkserial_relay_mem_ladder_decode (both). The BP sweep:
 *   - float32, forward-backward min-sum sweep
 *   - software prefetching for random LLR access
 *   - caller-provided buffers (no malloc per call)
 *   - optional offset min-sum (beta parameter)
 *   - random / block-shuffle check ordering
 *   - residual-based scheduling (random_order < 0)
 */

#include <math.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>

#include "ladder_graph.h"  /* the factor graph the plain sweep reads: LadderGraph */
#include "ladder_rules.h"  /* the message rules: the check factor's here */
#include "patch.h"   /* correlation patches: PatchGraph */
/* Safety clamp on the per-iteration relay bias; far above any real channel LLR,
 * it only guards against negative or extrapolating gamma. */
#define LAMBDA_CLIP 1e4f
/* Equal to LLR_MAX in ladder_rules.h (a test checks it). */
#define LADDER_LLR_MAX 20.0f

static inline float clip_llr(float x)
{
    if (x >  LAMBDA_CLIP) return  LAMBDA_CLIP;
    if (x < -LAMBDA_CLIP) return -LAMBDA_CLIP;
    return x;
}

/* The mechanism->ladder extrinsic's clamp: the sweep's own LLR_MAX, as on the
 * GPU, so both sweeps read the same extrinsic. */
static inline float clip_ladder(float x)
{
    if (x >  LADDER_LLR_MAX) return  LADDER_LLR_MAX;
    if (x < -LADDER_LLR_MAX) return -LADDER_LLR_MAX;
    return x;
}

#define MAX_DEG 4096

/* ── xorshift32 RNG ── */
static unsigned int xor32(unsigned int *state)
{
    unsigned int s = *state;
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    *state = s;
    return s;
}

/* ── Fisher-Yates shuffle ── */
static void shuffle(int *arr, int n, unsigned int *rng_state)
{
    for (int i = n - 1; i > 0; i--) {
        int j = (int)(xor32(rng_state) % (unsigned int)(i + 1));
        int tmp = arr[i];
        arr[i] = arr[j];
        arr[j] = tmp;
    }
}

/* Block shuffle: shuffle the order of blocks of size block_sz over [0..n);
 * elements within a block stay sequential. */
static void block_shuffle(int *check_order, int n, int block_sz, unsigned int *rng_state)
{
    int n_blocks = (n + block_sz - 1) / block_sz;
    int *block_idx;
    int on_heap = (n_blocks > 8192);
    if (on_heap)
        block_idx = (int *)malloc((size_t)n_blocks * sizeof(int));
    else
        block_idx = (int *)__builtin_alloca((size_t)n_blocks * sizeof(int));

    for (int b = 0; b < n_blocks; b++) block_idx[b] = b;
    shuffle(block_idx, n_blocks, rng_state);

    int pos = 0;
    for (int bi = 0; bi < n_blocks; bi++) {
        int b = block_idx[bi];
        int start = b * block_sz;
        int end = start + block_sz;
        if (end > n) end = n;
        for (int i = start; i < end; i++) {
            check_order[pos++] = i;
        }
    }

    if (on_heap) free(block_idx);
}

struct ladder_args {
    int n_P, ladder_every, n_all;
    /* The factor graph (ladder_graph.h); `sweep_scratch` holds
     * ladder_scratch_floats(...) of its maxima. */
    const LadderGraph *graph;
    float *sweep_scratch;
    /* The all-round mechanisms: no factor, a fixed open LLR each. */
    const int *all_cols;
    const float *all_llr;
    /* Correlation patches (patch.h) on the graph, per shot; NULL = none. */
    const PatchGraph *patch;
    const float *static_loss_prior;
    float blend_alpha, loss_damping;
    float *prior, *lam_lad, *lam_new, *lam_chk;  /* caller scratch, n_vars each */
};

/* ladder_sweep_patched.c: the patch step (patch messages, patched sweep),
 * out of line so the plain path compiles unchanged. */
void ladder_patch_step(const LadderGraph *g, const float *lam_chk, float *lam_lad,
                       float *scratch, const PatchGraph *pg);
void ladder_patch_reset(const PatchGraph *pg);

/* The loss prior a column the sweep wrote takes this iteration: the sweep's value `v`
 * blended toward the static loss prior (`blend_alpha`), then damped toward the
 * column's previous value (`loss_damping`). */
static inline float mix_loss(const struct ladder_args *lad, int j, float v)
{
    if (lad->blend_alpha < 1.0f && lad->static_loss_prior)
        v = lad->blend_alpha * v + (1.0f - lad->blend_alpha)
            * lad->static_loss_prior[j - lad->n_P];
    if (lad->loss_damping < 1.0f)
        v = lad->loss_damping * v + (1.0f - lad->loss_damping) * lad->lam_lad[j];
    return v;
}

/* Blend and damp, in lam_new, exactly the columns the sweep writes (the commons and
 * the members' mechanisms), as the GPU sweep does. Every other column keeps its
 * value. */
static void mix_written_columns(const struct ladder_args *lad)
{
    const LadderGraph *g = lad->graph;
    const int n_round = g->round_ptr[g->n_wire];
    for (int k = 0; k < g->common_ptr[n_round]; k++) {
        const int c = g->common_mech[k];
        lad->lam_new[c] = mix_loss(lad, c, lad->lam_new[c]);
    }
    for (int k = 0; k < g->member_mech_ptr[g->member_ptr[n_round]]; k++) {
        const int col = g->member_mechs[k];
        lad->lam_new[col] = mix_loss(lad, col, lad->lam_new[col]);
    }
}

/* Implementation shared by all four entry points. With `gamma == NULL` and
 * `lad == NULL` every relay and ladder branch is skipped: plain BP. */
static void relay_mem_impl(
    const int *indptr,
    const int *indices,
    int n_checks,
    int n_vars,
    int nnz,
    const uint8_t *syndrome,
    const float *channel_llr,
    int max_iter,
    const float *alpha_schedule,
    float beta,
    int random_order,
    unsigned int rng_seed,
    /* caller-provided buffers */
    float *llr,
    float *c2v,
    int *check_order,
    /* outputs */
    uint8_t *decoding,
    int *out_iters,
    int *out_converged,
    int *out_residual,
    /* relay memory (all four NULL/unused when gamma == NULL) */
    const float *gamma,          /* per-variable memory strength, n_vars */
    const float *m_init,         /* warm-start marginal, n_vars, or NULL */
    float *m_prev,               /* caller scratch, n_vars */
    float *lambda_prev,          /* caller scratch, n_vars */
    /* ladder (unused when lad == NULL): the sweep alternates with the check
     * sweep inside one iteration loop, on one RNG stream for the check order */
    const struct ladder_args *lad
)
{
    /* The stack arrays below hold MAX_DEG entries: refuse a larger check
     * degree before doing any work. */
    int max_row_deg = 0;
    for (int i = 0; i < n_checks; i++) {
        int d = indptr[i + 1] - indptr[i];
        if (d > max_row_deg) max_row_deg = d;
    }
    if (max_row_deg > MAX_DEG) {
        *out_iters = 0;
        *out_converged = 0;
        *out_residual = n_checks;
        for (int j = 0; j < n_vars; j++) decoding[j] = 0;
        return;
    }

    /* channel_llr NULL: warm start, keep llr and c2v (plain BP only; the relay
     * and ladder blocks read channel_llr). Otherwise a cold start. */
    if (channel_llr != NULL) {
        memcpy(llr, channel_llr, (size_t)n_vars * sizeof(float));
        memset(c2v, 0, (size_t)nnz * sizeof(float));
    }

    if (lad != NULL) {
        /* prior[] mirrors the prior currently added into llr[], for the delta
         * swap below. */
        memcpy(lad->prior, channel_llr, (size_t)n_vars * sizeof(float));
        /* lam_lad starts at channel_llr, which already carries BIG_LLR on the
         * masked-off loss columns, so an untrimmed graph is also right; on a
         * trimmed view the sweep overwrites every loss column.
         *
         * The all-round columns are set explicitly: channel_llr may carry them
         * blended, and the sweep never writes them. */
        memcpy(lad->lam_lad, channel_llr, (size_t)n_vars * sizeof(float));
        for (int k = 0; k < lad->n_all; k++)
            lad->lam_lad[lad->all_cols[k]] = lad->all_llr[k];
        /* A cold start begins the correlation patches' messages afresh. */
        if (lad->patch) ladder_patch_reset(lad->patch);
    }

    /* Relay-memory init: llr = Lambda(1) = (1-gamma)*Lambda0 + gamma*M(0), with
     * M(0) the previous leg's marginal (m_init) or the channel prior.
     *
     * gamma[j] == 0 skips the column here and in the loop below, so it stays
     * bit-identical to no relay (-ffast-math may round even an identity blend).
     * The caller zeroes gamma on the columns the ladder owns. lambda_prev and
     * m_prev stay uninitialized on skipped columns, which are never read. */
    if (gamma != NULL) {
        for (int j = 0; j < n_vars; j++) {
            if (gamma[j] == 0.0f) continue;
            float Mp = (m_init != NULL) ? m_init[j] : channel_llr[j];
            float lam = (1.0f - gamma[j]) * channel_llr[j] + gamma[j] * Mp;
            if (lam >  LAMBDA_CLIP) lam =  LAMBDA_CLIP;
            if (lam < -LAMBDA_CLIP) lam = -LAMBDA_CLIP;
            m_prev[j]      = Mp;
            lambda_prev[j] = lam;
            llr[j]         = lam;
        }
    }

    for (int i = 0; i < n_checks; i++) check_order[i] = i;
    unsigned int rng = (rng_seed != 0) ? rng_seed : 42u;

    float fwd_min[MAX_DEG];
    float fwd_sign[MAX_DEG];
    float v2c_val[MAX_DEG];

    int last_residual = n_checks;
    int it;
    for (it = 1; it <= max_iter; it++) {

        if (random_order == 1) {
            shuffle(check_order, n_checks, &rng);
        } else if (random_order >= 2) {
            block_shuffle(check_order, n_checks, random_order, &rng);
        }

        float alpha = alpha_schedule[it - 1];

        if (lad != NULL) {
            const int every = lad->ladder_every > 0 ? lad->ladder_every : 1;
            if (lad->blend_alpha <= 0.0f) {
                /* Ladder bypassed: the loss block is pinned to the unscaled
                 * static prior (the delta swap moves llr onto it). This is not
                 * mask mode for a scaled or noised leg, so the Python engine
                 * refuses the ladder policy at blend_alpha <= 0. */
                if (it == 1 && lad->static_loss_prior != NULL)
                    for (int j = lad->n_P; j < n_vars; j++)
                        lad->lam_lad[j] = lad->static_loss_prior[j - lad->n_P];
            } else if ((it - 1) % every == 0) {
                /* The sweep reads the mechanism->ladder extrinsic, the belief
                 * minus the ladder's own prior, zero off the loss block;
                 * passing `llr` would feed the ladder its own output. */
                for (int j = 0; j < lad->n_P; j++)
                    lad->lam_chk[j] = 0.0f;
                for (int j = lad->n_P; j < n_vars; j++)
                    lad->lam_chk[j] = clip_ladder(llr[j] - lad->prior[j]);
                memcpy(lad->lam_new, lad->lam_lad,
                       (size_t)n_vars * sizeof(float));
                /* correlation patches: the patched sweep's own unit */
                if (lad->patch)
                    ladder_patch_step(lad->graph, lad->lam_chk, lad->lam_new,
                                      lad->sweep_scratch, lad->patch);
                else
                ladder_sweep_all(lad->graph, lad->lam_chk, lad->lam_new,
                                 lad->sweep_scratch);
                if (lad->blend_alpha < 1.0f || lad->loss_damping < 1.0f)
                    mix_written_columns(lad);
                for (int j = lad->n_P; j < n_vars; j++)
                    lad->lam_lad[j] = clip_llr(lad->lam_new[j]);
            }
            /* Delta swap: assigning llr[j] outright would discard the check
             * messages accumulated on the column. */
            for (int j = lad->n_P; j < n_vars; j++) {
                float newp = lad->lam_lad[j];
                llr[j] += newp - lad->prior[j];
                lad->prior[j] = newp;
            }
        }

        /* Relay memory, Eq. 4 of arXiv:2506.01779: re-derive the bias from the
         * marginal M(t-1) and add only the delta, keeping the check messages
         * in llr. The gamma == 0 skip keeps exactness (see the init loop). */
        if (gamma != NULL && it > 1) {
            for (int j = 0; j < n_vars; j++) {
                if (gamma[j] == 0.0f) continue;
                float lam = (1.0f - gamma[j]) * channel_llr[j]
                          + gamma[j] * m_prev[j];
                if (lam >  LAMBDA_CLIP) lam =  LAMBDA_CLIP;
                if (lam < -LAMBDA_CLIP) lam = -LAMBDA_CLIP;
                llr[j]        += lam - lambda_prev[j];
                lambda_prev[j] = lam;
            }
        }

        /* ── Check-serial sweep: forward-backward ── */
        for (int ci = 0; ci < n_checks; ci++) {
            int i = check_order[ci];
            int start = indptr[i];
            int end   = indptr[i + 1];
            int deg   = end - start;
            if (deg == 0) continue;

            /* Step 1: V2C = llr[j] - old_c2v[edge] */
            for (int k = 0; k < deg; k++) {
                if (k + 16 < deg)
                    __builtin_prefetch(&llr[indices[start + k + 16]], 0, 1);
                v2c_val[k] = llr[indices[start + k]] - c2v[start + k];
            }

            /* Step 2: Forward pass, accumulate running min and sign */
            float rmin  = 1e15f;
            float rsign = (syndrome[i] == 0) ? 1.0f : -1.0f;

            for (int k = 0; k < deg; k++) {
                fwd_min[k]  = rmin;
                fwd_sign[k] = rsign;

                float av = fabsf(v2c_val[k]);
                if (av < rmin) rmin = av;
                if (v2c_val[k] < 0.0f) rsign = -rsign;
            }

            /* Step 3: Backward pass + update c2v and llr */
            rmin  = 1e15f;
            rsign = 1.0f;

            for (int k = deg - 1; k >= 0; k--) {
                float emin  = (fwd_min[k] < rmin) ? fwd_min[k] : rmin;
                if (beta > 0.0f)
                    emin = minsum_offset(emin, beta);
                float esign = fwd_sign[k] * rsign;

                float new_c2v = check_to_var(esign, emin, alpha);

                int j = indices[start + k];
                llr[j] = v2c_val[k] + new_c2v;
                c2v[start + k] = new_c2v;

                float av = fabsf(v2c_val[k]);
                if (av < rmin) rmin = av;
                if (v2c_val[k] < 0.0f) rsign = -rsign;
            }
        }

        /* Relay memory: M(it), the current marginal, for the next iteration. */
        if (gamma != NULL) {
            memcpy(m_prev, llr, (size_t)n_vars * sizeof(float));
        }

        /* ── Convergence check ── */
        {
            int residual = 0;
            if (random_order < 0) {
                /* Residual-based scheduling: unsatisfied checks first, then
                 * satisfied ones, each group shuffled. */
                for (int i = 0; i < n_checks; i++) {
                    uint8_t s = 0;
                    for (int k = indptr[i]; k < indptr[i + 1]; k++) {
                        if (llr[indices[k]] < 0.0f) s ^= 1;
                    }
                    if (s != syndrome[i]) {
                        residual++;
                        check_order[i] = -1;  /* temp: unsatisfied */
                    } else {
                        check_order[i] = 0;   /* temp: satisfied */
                    }
                }
                /* Partition into [unsat | sat], on the heap so a large
                 * n_checks cannot overflow the stack. */
                int *buf = (int *)malloc((size_t)n_checks * sizeof(int));
                if (buf == NULL) {
                    /* out of memory: return the current state unconverged */
                    *out_iters = it;
                    *out_converged = 0;
                    *out_residual = residual;
                    for (int j = 0; j < n_vars; j++)
                        decoding[j] = (llr[j] < 0.0f) ? 1 : 0;
                    return;
                }
                int n_unsat = 0, n_sat = 0;
                for (int i = 0; i < n_checks; i++) {
                    if (check_order[i] == -1)
                        buf[n_unsat++] = i;
                }
                int offset = n_unsat;
                for (int i = 0; i < n_checks; i++) {
                    if (check_order[i] == 0)
                        buf[offset + n_sat++] = i;
                }
                shuffle(buf, n_unsat, &rng);
                shuffle(buf + n_unsat, n_sat, &rng);
                memcpy(check_order, buf, (size_t)n_checks * sizeof(int));
                free(buf);
            } else {
                for (int i = 0; i < n_checks; i++) {
                    uint8_t s = 0;
                    for (int k = indptr[i]; k < indptr[i + 1]; k++) {
                        if (llr[indices[k]] < 0.0f) s ^= 1;
                    }
                    if (s != syndrome[i]) residual++;
                }
            }
            last_residual = residual;
            if (residual == 0) {
                *out_iters = it;
                *out_converged = 1;
                *out_residual = 0;
                goto done;
            }
        }
    }

    *out_iters = max_iter;
    *out_converged = 0;
    *out_residual = last_residual;

done:
    for (int j = 0; j < n_vars; j++) {
        decoding[j] = (llr[j] < 0.0f) ? 1 : 0;
    }
}

/* ── Public symbols ─────────────────────────────────────────────────────────
 * Four thin entry points over one implementation: plain BP, mem relay,
 * ladder, mem relay + ladder. */

void checkserial_relay_mem_ladder_decode(
    const int *indptr, const int *indices, int n_checks, int n_vars, int nnz,
    const uint8_t *syndrome, const float *channel_llr, int max_iter,
    const float *alpha_schedule, float beta, int random_order,
    unsigned int rng_seed,
    float *llr, float *c2v, int *check_order,
    const float *gamma, const float *m_init, float *m_prev, float *lambda_prev,
    int n_P, const LadderGraph *graph, float *sweep_scratch,
    int n_all, const int *all_cols, const float *all_llr,
    const float *static_loss_prior, float blend_alpha, int ladder_every,
    float loss_damping, const PatchGraph *patch,
    float *prior, float *lam_lad, float *lam_new, float *lam_chk,
    uint8_t *decoding, int *out_iters, int *out_converged, int *out_residual);

/*
 * checkserial_bp_decode_fast: Check-serial min-sum BP (float32).
 *
 * Parameters:
 *   indptr, indices:  CSR format of parity check matrix H (n_checks × n_vars)
 *   syndrome:         target syndrome (n_checks uint8)
 *   channel_llr:      initial LLR priors (n_vars float32); NULL keeps llr and
 *                     c2v as they are (a warm start) -- plain BP only: the
 *                     relay and ladder paths read channel_llr throughout
 *   max_iter:         maximum BP iterations
 *   alpha_schedule:   normalization factor per iteration (length max_iter)
 *   beta:             offset min-sum parameter (0 = pure min-sum)
 *   random_order:     0=fixed, 1=full shuffle, >=2=block shuffle, <0=residual-based
 *   rng_seed:         seed for check ordering randomization
 *
 * Caller-provided buffers:
 *   llr:              variable LLR posteriors (n_vars float32)
 *   c2v:              check-to-variable messages (nnz float32)
 *   check_order:      check processing order (n_checks int32)
 *
 * Outputs:
 *   decoding:         hard decision (n_vars uint8)
 *   out_iters:        iterations used
 *   out_converged:    1 if all checks satisfied, 0 otherwise
 *   out_residual:     number of unsatisfied checks at termination
 *
 * Constraints:
 *   - Each check must have degree <= MAX_DEG. Otherwise the function returns
 *     at once with out_converged=0 and out_residual=n_checks.
 *   - beta>0 with random_order=0 can fail to converge on small dense codes
 *     (an algorithmic interaction, not a kernel bug). The decoder always
 *     uses beta=0, random_order=1.
 */
void checkserial_bp_decode_fast(
    const int *indptr, const int *indices, int n_checks, int n_vars, int nnz,
    const uint8_t *syndrome, const float *channel_llr, int max_iter,
    const float *alpha_schedule, float beta, int random_order,
    unsigned int rng_seed,
    float *llr, float *c2v, int *check_order,
    uint8_t *decoding, int *out_iters, int *out_converged, int *out_residual)
{
    relay_mem_impl(indptr, indices, n_checks, n_vars, nnz, syndrome,
                   channel_llr, max_iter, alpha_schedule, beta, random_order,
                   rng_seed, llr, c2v, check_order, decoding, out_iters,
                   out_converged, out_residual,
                   NULL, NULL, NULL, NULL, NULL);
}

/* The mem relay: the bias is re-blended toward the running marginal every
 * iteration, and marginals warm-start across legs via `m_init` while messages
 * (c2v) reset. */
void checkserial_relay_mem_decode(
    const int *indptr, const int *indices, int n_checks, int n_vars, int nnz,
    const uint8_t *syndrome, const float *channel_llr, int max_iter,
    const float *alpha_schedule, float beta, int random_order,
    unsigned int rng_seed,
    float *llr, float *c2v, int *check_order,
    const float *gamma, const float *m_init, float *m_prev, float *lambda_prev,
    uint8_t *decoding, int *out_iters, int *out_converged, int *out_residual)
{
    relay_mem_impl(indptr, indices, n_checks, n_vars, nnz, syndrome,
                   channel_llr, max_iter, alpha_schedule, beta, random_order,
                   rng_seed, llr, c2v, check_order, decoding, out_iters,
                   out_converged, out_residual,
                   gamma, m_init, m_prev, lambda_prev, NULL);
}

/* ── Ladder path ────────────────────────────────────────────────────────────
 * BP with live loss inference: the ladder sweep (ladder_sweep.c) alternates
 * with the check sweep inside relay_mem_impl's iteration loop, as on the GPU.
 */
void checkserial_ladder_decode(
    const int *indptr, const int *indices, int n_checks, int n_vars, int nnz,
    const uint8_t *syndrome, const float *channel_llr, int max_iter,
    const float *alpha_schedule, float beta, int random_order,
    unsigned int rng_seed,
    float *llr, float *c2v, int *check_order,
    int n_P, const LadderGraph *graph, float *sweep_scratch,
    int n_all, const int *all_cols, const float *all_llr,
    const float *static_loss_prior, float blend_alpha, int ladder_every,
    float loss_damping, const PatchGraph *patch,
    float *prior, float *lam_lad, float *lam_new, float *lam_chk,
    uint8_t *decoding, int *out_iters, int *out_converged, int *out_residual)
{
    /* NULL relay arguments through the combined entry: the ladder-only path,
     * with ladder_args assembled in one place. */
    checkserial_relay_mem_ladder_decode(
        indptr, indices, n_checks, n_vars, nnz, syndrome, channel_llr,
        max_iter, alpha_schedule, beta, random_order, rng_seed,
        llr, c2v, check_order,
        NULL, NULL, NULL, NULL,
        n_P, graph, sweep_scratch, n_all, all_cols, all_llr,
        static_loss_prior, blend_alpha, ladder_every, loss_damping, patch,
        prior, lam_lad, lam_new, lam_chk,
        decoding, out_iters, out_converged, out_residual);
}

/* ── Mem relay + ladder ──────────────────────────────────────────────────
 * Both mechanisms in one iteration loop, on a trimmed per-shot view. The
 * caller zeroes gamma on the columns the ladder owns. With gamma all zeros this
 * is bit-identical to checkserial_ladder_decode. */
void checkserial_relay_mem_ladder_decode(
    const int *indptr, const int *indices, int n_checks, int n_vars, int nnz,
    const uint8_t *syndrome, const float *channel_llr, int max_iter,
    const float *alpha_schedule, float beta, int random_order,
    unsigned int rng_seed,
    float *llr, float *c2v, int *check_order,
    const float *gamma, const float *m_init, float *m_prev, float *lambda_prev,
    int n_P, const LadderGraph *graph, float *sweep_scratch,
    int n_all, const int *all_cols, const float *all_llr,
    const float *static_loss_prior, float blend_alpha, int ladder_every,
    float loss_damping, const PatchGraph *patch,
    float *prior, float *lam_lad, float *lam_new, float *lam_chk,
    uint8_t *decoding, int *out_iters, int *out_converged, int *out_residual)
{
    struct ladder_args lad;
    lad.n_P = n_P; lad.ladder_every = ladder_every;
    lad.graph = graph; lad.sweep_scratch = sweep_scratch;
    lad.n_all = n_all; lad.all_cols = all_cols; lad.all_llr = all_llr;
    lad.patch = patch;
    lad.static_loss_prior = static_loss_prior;
    lad.blend_alpha = blend_alpha;
    lad.loss_damping = loss_damping;
    lad.prior = prior; lad.lam_lad = lam_lad; lad.lam_new = lam_new;
    lad.lam_chk = lam_chk;

    relay_mem_impl(indptr, indices, n_checks, n_vars, nnz, syndrome,
                   channel_llr, max_iter, alpha_schedule, beta, random_order,
                   rng_seed, llr, c2v, check_order, decoding, out_iters,
                   out_converged, out_residual,
                   gamma, m_init, m_prev, lambda_prev, &lad);
}

