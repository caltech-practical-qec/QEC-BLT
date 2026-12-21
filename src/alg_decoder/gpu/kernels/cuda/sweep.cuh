/* The ladder sweep on the decoder's factor graph (`loss/graph.py` FactorGraph),
 * one thread per (wire, shot), two kernels:
 *
 *   CHAIN_SWEEP      a wire of two or more rounds: the exact two-pass sweep of
 *                    its t/r chain, its commons and its rounds' conditional
 *                    exclusions;
 *   ONE_ROUND_SWEEP  a wire of one round: the unconditional exclusion over its
 *                    members.
 *
 * Each kernel takes the list of wires it runs (`wire_ids`, `../sweep.py`).
 * Emitted into BP's and Relay-BP's captured graphs once per iteration, they
 * rewrite the active loss columns' priors from the check-side evidence.
 *
 * The C sweep is the reference. The message rules are `ladder_rules.h`,
 * compiled here as device functions, and the kernels follow
 * `ladder_sweep_patched.c`'s `sweep_chain_patched` and `sweep_one_round_patched`
 * statement for statement. A thread reads `clip(posterior - prior)` where the C
 * sweep reads `lam_chk`, and writes `prior` where it writes `lam_lad`. The
 * sweep uses the accurate `logf`/`expf`, not `__logf`: intrinsic error would
 * compound along a chain of `logaddexp`.
 *
 * Compile-time sections (flags set by `sources.sweep_source`):
 *   SWEEP_SOFT   the soft-conditional merge (`../sweep_soft.py`), per graph
 *                edge: a soft edge's factor becomes the general conditional,
 *                and a soft plain member's messages pass through `bsc_llr`.
 *   SWEEP_PATCH  correlation patches (`../sweep_patch.py`): a patched chain's
 *                temporal factors carry its active pairs' weights, a patched
 *                one-round wire's exclusion the location model; arithmetic
 *                from `patch.h`. Soft arguments precede patch arguments.
 *   SWEEP_QUANT  fixed point (`../quant.py` SweepQuant), defined only when on:
 *                every stored value is a multiple of SQ_STEP saturated at
 *                SQ_MAX, every two-term log-sum-exp is max* with a correction
 *                table (entries for d below SQ_TABLE_D), and extrinsics are
 *                clipped at SQ_CLIP. It reaches the rules through LADDER_QUANT
 *                and the patches through PATCH_Q. NEG_INF is a flag, never
 *                rounded.
 * The widths MAX_ROUNDS, CHAIN_MEMBERS, ONE_MEMBERS and MAX_DUMMY are the
 * graph's own maxima.
 *
 * Buffers: `prior` and `posterior` are (n_vars, B), indexed [col * B + b]. The
 * re-sync recomputes the posterior from the prior every layer, so writing
 * `prior` mid-graph takes effect directly. Relay-BP hands the sweep its
 * `prior_in` as `prior`, so a column with gamma != 0 reads the check-side
 * extrinsic plus gamma (M_prev - prior_in). Each column is on at most one
 * node, so a thread writes only its own wire's columns; a soft edge reads its
 * blockers' priors only for their liveness, which no sweep changes.
 *
 * Frozen columns are never written: an inactive wire's thread returns at once.
 * What the sweep writes is clamped below the freeze threshold (`clip_out`), so
 * an active column it believes unlikely never reads as frozen. */

extern "C" {

/* the message rules (and LLR_MAX, NEG_INF), as device functions */
#define LADDER_INLINE __device__ static __forceinline__
#define LADDER_FN     __device__ static

#ifdef SWEEP_QUANT
/* A value as the sweep word holds it: the nearest multiple of SQ_STEP, saturated
 * at SQ_MAX; an impossible state (at or below the rules' NEG_INF) stays a flag. */
__device__ static __forceinline__ float sq_round(float x) {
    if (x <= -1e30f) return -1e30f;
    const float q = SQ_STEP * rintf(x / SQ_STEP);
    return fminf(fmaxf(q, -SQ_MAX), SQ_MAX);
}
/* max*'s correction for a difference d >= 0 on the grid: the table's entry
 * log(1 + e^-d), on the grid, for d below the table's extent; 0 past it. */
__device__ static __forceinline__ float sq_lse_corr(float d) {
    return d < SQ_TABLE_D ? sq_round(log1pf(expf(-d))) : 0.0f;
}
#define LADDER_QUANT       1
#define LADDER_Q(x)        sq_round(x)
#define LADDER_LSE_CORR(d) sq_lse_corr(d)
#define LADDER_QCLIP       SQ_CLIP
#define PATCH_Q(x)         sq_round(x)
/* a sum this file forms, rounded; acc += x, rounded */
#define SQ(x)              sq_round(x)
#define SQ_ADD(acc, x)     ((acc) = sq_round((acc) + (x)))
/* the log of one of the graph's probabilities, as the float sweep guards it */
#define SQ_LOGP(p)         sq_round(logf((p) > 0.0f ? (p) : 1e-30f))
#else
#define SQ(x)              (x)
#define SQ_ADD(acc, x)     ((acc) += (x))
#define SQ_LOGP(p)         logf((p) > 0.0f ? (p) : 1e-30f)
#endif

#include "../../../cpu/kernels/ladder_rules.h"

/* Output clamp for values written into the prior, below the freeze threshold:
 * a prior at or above it is frozen for every remaining relay leg, and "believed
 * unlikely" must not become "impossible". */
__device__ static __forceinline__ float clip_out(float x, float max_out) {
    if (x >  max_out) return  max_out;
    if (x < -LLR_MAX) return -LLR_MAX;
    return x;
}

#if SWEEP_PATCH
/* the CPU kernel's patch arithmetic, as device functions */
#define PATCH_FN __device__ static __forceinline__
#define PATCH_DEVICE_ONLY
#include "../../../cpu/kernels/patch.h"
#endif

/* The factor graph's CSR arrays (as `ladder_graph.h` LadderGraph). */
typedef struct {
    const int   *round_ptr;
    const float *round_P;
    const float *round_p_empty;
    const int   *common_ptr;
    const int   *common_mech;
    const float *common_p;
    const int   *member_ptr;
    const float *member_p;
    const int   *member_mech_ptr;
    const int   *member_mechs;
    const float *member_mech_p;
} SweepGraph;

/* One lane's view of the decoder's buffers. */
typedef struct {
    const float *posterior;   /* (n_vars, B) */
    float       *prior;       /* (n_vars, B), written */
    const float *static_llr;  /* (n_vars) blend target; unread at blend_alpha 1 */
    float blend_alpha, max_out;
    int B, b;
#if SWEEP_SOFT
    /* per edge: the Pauli p1 it would merge (0: none), and that Pauli's earlier
     * twins (a CSR over the edges), for the common edges (c) and the member
     * edges (x) */
    const float *p1c; const int *blk_ptr_c; const int *blk_col_c;
    const float *p1x; const int *blk_ptr_x; const int *blk_col_x;
#endif
} Lane;

/* clip(posterior - prior) of column col on this lane: the C sweep's lam_chk[col].
 * In Relay-BP it also holds the memory term on a column with gamma != 0. */
__device__ static __forceinline__ float lane_chk(const Lane *L, int col) {
    const long long i = (long long)col * L->B + L->b;
    return clip_f(L->posterior[i] - L->prior[i]);
}

/* Write the sweep's message v to column col: the C sweep's lam_lad[col] = clip_f(v),
 * blended toward the static prior below blend_alpha 1 and clamped at max_out. */
__device__ static __forceinline__ void lane_write(const Lane *L, int col, float v) {
    if (L->blend_alpha < 1.0f)
        v = L->blend_alpha * v + (1.0f - L->blend_alpha) * L->static_llr[col];
    L->prior[(long long)col * L->B + L->b] = clip_out(v, L->max_out);
}

#if SWEEP_SOFT
/* The Pauli p1 edge e merges on this lane, or 0 when the edge is hard. Soft
 * means it has a Pauli twin and no earlier twin of that Pauli is live in the
 * lane's prior. */
__device__ static __forceinline__ float soft_p1(const Lane *L, const float *p1,
                                                const int *bptr, const int *bcol, int e) {
    if (!(p1[e] > 0.0f)) return 0.0f;
    for (int k = bptr[e]; k < bptr[e + 1]; k++)
        if (L->prior[(long long)bcol[k] * L->B + L->b] < SOFT_THR) return 0.0f;
    return p1[e];
}
#endif

/* -- a round's commons and members (as ladder_sweep_common.h) --------------- */

/* The message common k sends its t node: the common factor's conditional, hard
 * or (merged with a Pauli of probability s) soft. */
__device__ static __forceinline__ float common_to_t(const SweepGraph *g, const Lane *L,
                                                    int k) {
    const float p = g->common_p[k];
    const float lc = lane_chk(L, g->common_mech[k]);
#if SWEEP_SOFT
    const float s = soft_p1(L, L->p1c, L->blk_ptr_c, L->blk_col_c, k);
    if (s > 0.0f) return cond_to_var(lc, xor_p(p, s), s);
#endif
    return hard_cond_to_var(lc, p);
}

/* The message common k sends its mechanism, from its t node's belief lam_X. */
__device__ static __forceinline__ float common_to_mech(const SweepGraph *g,
                                                       const Lane *L, int k,
                                                       float lam_X) {
    const float p = g->common_p[k];
#if SWEEP_SOFT
    const float s = soft_p1(L, L->p1c, L->blk_ptr_c, L->blk_col_c, k);
    if (s > 0.0f) return cond_to_mech(lam_X, xor_p(p, s), s);
#endif
    return hard_cond_to_mech(lam_X, p);
}

/* Whether member m is one mechanism at member_mech_p = 1: the mechanism is the
 * member node itself, with no unique factor between them. */
__device__ static __forceinline__ int plain_member(const SweepGraph *g, int m) {
    const int j = g->member_mech_ptr[m];
    return g->member_mech_ptr[m + 1] - j == 1 && g->member_mech_p[j] == 1.0f;
}

/* The message mechanism edge j sends its dummy node: the unique factor's
 * conditional at member_mech_p, hard or soft. */
__device__ static __forceinline__ float edge_to_dummy(const SweepGraph *g, const Lane *L,
                                                      int j) {
    const float a = g->member_mech_p[j];
    const float lc = lane_chk(L, g->member_mechs[j]);
#if SWEEP_SOFT
    const float s = soft_p1(L, L->p1x, L->blk_ptr_x, L->blk_col_x, j);
    if (s > 0.0f) return cond_to_var(lc, xor_p(a, s), s);
#endif
    return hard_cond_to_var(lc, a);
}

/* Round r's members, in order: their log priors into lp, their extrinsics into
 * le (a plain member's mechanism's, a dummy's sum over its edges). Returns how
 * many. */
__device__ static int gather_members(const SweepGraph *g, const Lane *L, int r,
                                     float *lp, float *le) {
    int n_live = 0;
    for (int m = g->member_ptr[r]; m < g->member_ptr[r + 1]; m++) {
        float pv = g->member_p[m];
        lp[n_live] = SQ_LOGP(pv);
        if (plain_member(g, m)) {
            const int j = g->member_mech_ptr[m];
            le[n_live] = lane_chk(L, g->member_mechs[j]);
#if SWEEP_SOFT
            const float s = soft_p1(L, L->p1x, L->blk_ptr_x, L->blk_col_x, j);
            if (s > 0.0f) le[n_live] = bsc_llr(le[n_live], s);
#endif
        } else {
            float s = 0.0f;
            for (int j = g->member_mech_ptr[m]; j < g->member_mech_ptr[m + 1]; j++)
                SQ_ADD(s, edge_to_dummy(g, L, j));
            le[n_live] = s;
        }
        n_live++;
    }
    return n_live;
}

/* Write round r's members' out-messages: out_e[k] is the exclusion's message
 * to member k. A plain member's mechanism takes it as is; a dummy passes it on
 * to each of its mechanisms with its other edges' messages added (own[] holds
 * them, MAX_DUMMY floats). */
__device__ static void scatter_members(const SweepGraph *g, const Lane *L, int r,
                                       const float *out_e, float *own) {
    for (int m = g->member_ptr[r], k = 0; m < g->member_ptr[r + 1]; m++, k++) {
        const int j0 = g->member_mech_ptr[m], j1 = g->member_mech_ptr[m + 1];
        if (plain_member(g, m)) {
            float v = out_e[k];
#if SWEEP_SOFT
            const float s = soft_p1(L, L->p1x, L->blk_ptr_x, L->blk_col_x, j0);
            if (s > 0.0f) v = bsc_llr(v, s);
#endif
            lane_write(L, g->member_mechs[j0], v);
            continue;
        }
        for (int j = j0; j < j1; j++)
            own[j - j0] = edge_to_dummy(g, L, j);
        for (int j = j0; j < j1; j++) {
            float lam_d = out_e[k];
            for (int i = j0; i < j1; i++)
                if (i != j) SQ_ADD(lam_d, own[i - j0]);
            const float a = g->member_mech_p[j];
            float v;
#if SWEEP_SOFT
            const float s = soft_p1(L, L->p1x, L->blk_ptr_x, L->blk_col_x, j);
            if (s > 0.0f)
                v = cond_to_mech(lam_d, xor_p(a, s), s);
            else
#endif
                v = hard_cond_to_mech(lam_d, a);
            lane_write(L, g->member_mechs[j], v);
        }
    }
}

/* The kernels' common arguments, after the wire list: the graph, the lanes'
 * activity and the decoder's buffers. */
#define SWEEP_ARGS                                                                  \
    const int*   __restrict__ round_ptr,       /* (n_wire+1)                    */  \
    const float* __restrict__ round_P,         /* (n_round)                     */  \
    const float* __restrict__ round_p_empty,   /* (n_round)                     */  \
    const int*   __restrict__ common_ptr,      /* (n_round+1)                   */  \
    const int*   __restrict__ common_mech,     /* (n_common) global col         */  \
    const float* __restrict__ common_p,        /* (n_common)                    */  \
    const int*   __restrict__ member_ptr,      /* (n_round+1)                   */  \
    const float* __restrict__ member_p,        /* (n_member)                    */  \
    const int*   __restrict__ member_mech_ptr, /* (n_member+1)                  */  \
    const int*   __restrict__ member_mechs,    /* (n_member_mech) global col    */  \
    const float* __restrict__ member_mech_p,   /* (n_member_mech)               */  \
    const unsigned char* __restrict__ wire_active, /* (n_wire*B)                */  \
    const unsigned char* __restrict__ found,   /* (B) 1 = frozen lane, skip     */  \
    const float* __restrict__ static_llr,      /* (n_vars) blend target         */  \
    const float* __restrict__ posterior,       /* (n_vars*B)                    */  \
    float*       __restrict__ prior,           /* (n_vars*B)  written           */  \
    const float blend_alpha, const float max_out, const int B

/* This thread's graph and lane, from SWEEP_ARGS. */
#define SWEEP_VIEW(g, L)                                                            \
    SweepGraph g;                                                                   \
    g.round_ptr = round_ptr; g.round_P = round_P; g.round_p_empty = round_p_empty;  \
    g.common_ptr = common_ptr; g.common_mech = common_mech; g.common_p = common_p;  \
    g.member_ptr = member_ptr; g.member_p = member_p;                               \
    g.member_mech_ptr = member_mech_ptr; g.member_mechs = member_mechs;             \
    g.member_mech_p = member_mech_p;                                                \
    Lane L;                                                                         \
    L.posterior = posterior; L.prior = prior; L.static_llr = static_llr;            \
    L.blend_alpha = blend_alpha; L.max_out = max_out; L.B = B; L.b = b

/* The soft merge's arguments: its per-edge tables (`../sweep_soft.py`). */
#define SOFT_ARGS                                                                   \
    const float* __restrict__ soft_p1c,   /* (n_common) a common edge's Pauli p1 */ \
    const int*   __restrict__ blk_ptr_c,  /* (n_common+1) its earlier twins     */  \
    const int*   __restrict__ blk_col_c,                                            \
    const float* __restrict__ soft_p1x,   /* (n_member_mech) a member edge's    */  \
    const int*   __restrict__ blk_ptr_x,                                            \
    const int*   __restrict__ blk_col_x
#define SOFT_VIEW(L)                                                                \
    L.p1c = soft_p1c; L.blk_ptr_c = blk_ptr_c; L.blk_col_c = blk_col_c;             \
    L.p1x = soft_p1x; L.blk_ptr_x = blk_ptr_x; L.blk_col_x = blk_col_x

/*
 * CHAIN_SWEEP: one exact two-pass sweep per (chain wire, shot), the C sweep's
 * sweep_chain_patched. grid (n_ids, ceil(B/bw)), block (bw), with `bw` the
 * sweeper's block width.
 */
__global__ void CHAIN_SWEEP(
    const int* __restrict__ wire_ids,   /* (n_ids) the wires of two or more rounds */
    const int n_ids,
    SWEEP_ARGS
#if SWEEP_SOFT
    , SOFT_ARGS
#endif
#if SWEEP_PATCH
    ,
    const float* __restrict__ p_logF,
    const unsigned char* __restrict__ p_active,
    const int* __restrict__ p_lad_ep_ptr,
    const int* __restrict__ p_lad_ep_id,
    const int* __restrict__ p_lad_ep_rung,
    float* __restrict__ p_msg,
    float* __restrict__ p_ext
#endif
) {
    const int id = blockIdx.x;
    const int b = blockIdx.y * blockDim.x + threadIdx.x;
    if (id >= n_ids || b >= B) return;
    /* A lane Relay-BP froze at its quorum: leave its prior_in alone (BP passes
     * all zeros). */
    if (found[b]) return;
    const int w = wire_ids[id];
    if (!wire_active[(long long)w * B + b]) return;  /* inactive: leave BIG_LLR */
    SWEEP_VIEW(G, L);
#if SWEEP_SOFT
    SOFT_VIEW(L);
#endif
    const SweepGraph *g = &G;
    const int r0 = g->round_ptr[w], R = g->round_ptr[w + 1] - r0;

    float logP[MAX_ROUNDS], evT[MAX_ROUNDS], evR[MAX_ROUNDS], evT_common[MAX_ROUNDS];
    float evX_excl[MAX_ROUNDS], fwd[MAX_ROUNDS], bwd[MAX_ROUNDS];
    float lp[CHAIN_MEMBERS], le[CHAIN_MEMBERS], out_e[CHAIN_MEMBERS];
    float terms[CHAIN_MEMBERS], own[MAX_DUMMY];

    for (int i = 0; i < R; i++) {
        float p = g->round_P[r0 + i];
        logP[i] = SQ_LOGP(p);
    }

#if SWEEP_PATCH
    /* Correlation patches (patch.h): this lane's view, and the weights the wire's
     * active pairs put on its rounds' temporal factors for this shot (pw_c, pw_b);
     * the patched chain below runs with them. */
    float pw_c[MAX_ROUNDS], pw_b[MAX_ROUNDS];
    PatchGraph pg;
    pg.logF = p_logF; pg.active = p_active + b;
    pg.lad_ep_ptr = p_lad_ep_ptr; pg.lad_ep_id = p_lad_ep_id;
    pg.lad_ep_rung = p_lad_ep_rung;
    pg.msg = p_msg + b; pg.ext = p_ext + b; pg.st = B;
    const int patched = patch_ladder_in(&pg, w, R, pw_c, pw_b);
#endif

    /* ---- leaf evidence ---- */
    for (int i = 0; i < R; i++) {
        evT_common[i] = 0.0f;
        evX_excl[i]   = 0.0f;

        /* every common of the round sits on its t node (loss/graph.py refuses
         * one on a wire's first round, which has none) */
        for (int k = g->common_ptr[r0 + i]; k < g->common_ptr[r0 + i + 1]; k++)
            SQ_ADD(evT_common[i], common_to_t(g, &L, k));

        int n_live = gather_members(g, &L, r0 + i, lp, le);
        if (n_live == 1) {
            /* one member: the exclusion is the hard conditional r -> member at
             * a = member_p (its empty share is 1 - a by construction) */
            evX_excl[i] = hard_cond_to_var(le[0], g->member_p[g->member_ptr[r0 + i]]);
        } else if (n_live) {
            float pe = g->round_p_empty[r0 + i], to_X = 0.0f;
            /* message to the conditioning variable needs no lam_X */
            excl_messages(1, 0.0f, lp, le, n_live, SQ_LOGP(pe), out_e, &to_X, terms);
            evX_excl[i] = to_X;
        }
    }

    /* A round has an exclusion iff it has members. */
#define HAS_EXCL(i) (g->member_ptr[r0 + (i) + 1] > g->member_ptr[r0 + (i)])

    /* evT is defined on i = 1 .. R-1 (t_1 is redundant with t_2). evT[1] also
     * holds the init factor (-logP[0], patch-weighted) and round 0's exclusion
     * evidence, since round 0 conditions on t_1's slot. */
    for (int i = 1; i < R; i++)
        evT[i] = evT_common[i];
#if SWEEP_PATCH
    SQ_ADD(evT[1], -(patched ? SQ(logP[0] + pw_c[0]) : logP[0])
                       + (HAS_EXCL(0) ? evX_excl[0] : 0.0f));
#else
    SQ_ADD(evT[1], -logP[0] + (HAS_EXCL(0) ? evX_excl[0] : 0.0f));
#endif
    for (int i = 1; i < R; i++)
        evR[i] = HAS_EXCL(i) ? evX_excl[i] : 0.0f;

#if SWEEP_PATCH
    if (patched) {
        /* ---- forward and backward, through the patched temporal factors ---- */
        fwd[1] = 0.0f;
        for (int i = 1; i < R - 1; i++)
            fwd[i + 1] = ptemp_to_T_ip1(SQ(evT[i] + fwd[i]), evR[i], SQ(logP[i] + pw_c[i]),
                                        pw_b[i]);
        bwd[R - 1] = plast_to_T(evR[R - 1], SQ(logP[R - 1] + pw_c[R - 1]), pw_b[R - 1]);
        for (int i = R - 2; i >= 1; i--)
            bwd[i] = ptemp_to_T_i(SQ(evT[i + 1] + bwd[i + 1]), evR[i], SQ(logP[i] + pw_c[i]),
                                  pw_b[i]);
    } else
#endif
    {
        /* ---- forward pass ---- */
        fwd[1] = 0.0f;
        for (int i = 1; i < R - 1; i++)
            fwd[i + 1] = temporal_to_T_ip1(SQ(evT[i] + fwd[i]), evR[i], logP[i]);

        /* ---- backward pass ---- */
        bwd[R - 1] = last_to_T(evR[R - 1], logP[R - 1]);
        for (int i = R - 2; i >= 1; i--)
            bwd[i] = temporal_to_T_i(SQ(evT[i + 1] + bwd[i + 1]), evR[i], logP[i]);
    }

    /* ---- messages back to the mechanisms ---- */
    for (int i = 1; i < R; i++) {
        for (int k = g->common_ptr[r0 + i]; k < g->common_ptr[r0 + i + 1]; k++) {
            /* the t node's belief without this common's own message */
            float lam_X = SQ(fwd[i] + bwd[i] + (evT[i] - common_to_t(g, &L, k)));
            lane_write(&L, g->common_mech[k], common_to_mech(g, &L, k, lam_X));
        }
    }

    for (int i = 0; i < R; i++) {
        if (!HAS_EXCL(i)) continue;

        int n_live = gather_members(g, &L, r0 + i, lp, le);

        float lam_X;
#if SWEEP_PATCH
        if (patched)
            lam_X = pchain_to_R(i, R, evT, fwd, bwd, logP, pw_c, pw_b, evX_excl[0]);
        else
#endif
        if (i == 0)
            lam_X = SQ(fwd[1] + bwd[1] + (evT[1] - evX_excl[0]));
        else if (i < R - 1)
            lam_X = temporal_to_R(SQ(evT[i] + fwd[i]), SQ(evT[i + 1] + bwd[i + 1]), logP[i]);
        else
            lam_X = last_to_R(SQ(evT[R - 1] + fwd[R - 1]), logP[R - 1]);

        if (n_live == 1) {
            /* one member: the hard conditional r -> member (as in the leaf pass) */
            out_e[0] = hard_cond_to_mech(lam_X, g->member_p[g->member_ptr[r0 + i]]);
        } else {
            float pe = g->round_p_empty[r0 + i];
            excl_messages(1, lam_X, lp, le, n_live, SQ_LOGP(pe), out_e, 0, terms);
        }
        scatter_members(g, &L, r0 + i, out_e, own);
    }
#undef HAS_EXCL

#if SWEEP_PATCH
    /* ---- correlation patches: each patched round's temporal factor -> pi_g ---- */
    if (patched)
        patch_chain_out(&pg, w, R, evT, fwd, bwd, evR, logP, pw_c, pw_b);
#endif
}

/*
 * ONE_ROUND_SWEEP: the unconditional exclusion of a lost one-round wire, the C
 * sweep's sweep_one_round_patched. A wire with no member runs its patch steps
 * alone. grid (n_ids, ceil(B/bw)), block (bw), as CHAIN_SWEEP.
 */
__global__ void ONE_ROUND_SWEEP(
    const int* __restrict__ wire_ids,   /* (n_ids) the wires of one round */
    const int n_ids,
    SWEEP_ARGS
#if SWEEP_SOFT
    , SOFT_ARGS
#endif
#if SWEEP_PATCH
    ,
    const float* __restrict__ p_logF,
    const unsigned char* __restrict__ p_active,
    const int* __restrict__ p_anc_atom_ptr,
    const float* __restrict__ p_anc_atom_share,
    const int* __restrict__ p_anc_atom_member,
    const float* __restrict__ p_anc_atom_q,
    const int* __restrict__ p_anc_ep_ptr,
    const int* __restrict__ p_anc_ep_id,
    const int* __restrict__ p_anc_ep_atom,
    float* __restrict__ p_msg,
    float* __restrict__ p_ext
#endif
) {
    const int id = blockIdx.x;
    const int b = blockIdx.y * blockDim.x + threadIdx.x;
    if (id >= n_ids || b >= B) return;
    if (found[b]) return;                    /* frozen lane, as in CHAIN_SWEEP */
    const int w = wire_ids[id];
    if (!wire_active[(long long)w * B + b]) return;
    SWEEP_VIEW(G, L);
#if SWEEP_SOFT
    SOFT_VIEW(L);
#endif
    const SweepGraph *g = &G;
    const int r = g->round_ptr[w];

    float lp[ONE_MEMBERS], le[ONE_MEMBERS], out_e[ONE_MEMBERS], terms[ONE_MEMBERS];
    float own[MAX_DUMMY];

    int n_live = gather_members(g, &L, r, lp, le);
#if SWEEP_PATCH
    /* the location model under the wire's active pairs (patch.h) */
    PatchGraph pg;
    pg.logF = p_logF; pg.active = p_active + b;
    pg.anc_atom_ptr = p_anc_atom_ptr; pg.anc_atom_share = p_anc_atom_share;
    pg.anc_atom_member = p_anc_atom_member; pg.anc_atom_q = p_anc_atom_q;
    pg.anc_ep_ptr = p_anc_ep_ptr; pg.anc_ep_id = p_anc_ep_id;
    pg.anc_ep_atom = p_anc_ep_atom;
    pg.msg = p_msg + b; pg.ext = p_ext + b; pg.st = B;
    float pw_lwa[MAX_ANC_ATOMS], pw_lpe = 0.0f;
    const int patched = patch_atoms_in(&pg, w, n_live, pw_lwa, lp, &pw_lpe);
    if (n_live <= 0) {
        if (patched)
            patch_atoms_out(&pg, w, 0, pw_lwa, le);
        return;
    }
#else
    if (n_live <= 0) return;
#endif

    float pe = g->round_p_empty[r];
#if SWEEP_PATCH
    if (patched)
        excl_messages(0, 0.0f, lp, le, n_live, pw_lpe, out_e, 0, terms);
    else
#endif
    if (n_live == 1)  /* one member: its prior factor (the C sweep's rule) */
        out_e[0] = prior_to_mech(g->member_p[g->member_ptr[r]]);
    else
        excl_messages(0, 0.0f, lp, le, n_live, SQ_LOGP(pe), out_e, 0, terms);
#if SWEEP_PATCH
    if (patched)
        patch_atoms_out(&pg, w, n_live, pw_lwa, le);
#endif
    scatter_members(g, &L, r, out_e, own);
}

#ifdef SWEEP_QUANT
/* The section's arithmetic on n pairs, for the tests: max* (`logaddexp_f`) of
 * a[i] and b[i], and a[i] rounded to the word. grid (ceil(n/128)), block (128). */
__global__ void sweep_quant_probe(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ lse, float* __restrict__ rounded, const int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    lse[i] = logaddexp_f(a[i], b[i]);
    rounded[i] = sq_round(a[i]);
}
#endif

#if SWEEP_PATCH
/* Factor -> endpoint messages of every pair, from the extrinsics the previous
 * sweep left (patch.h patch_update_one). grid (n_patch, ceil(B/bw)), block (bw). */
__global__ void patch_msgs(
    const float* __restrict__ p_logF,
    const unsigned char* __restrict__ p_active,
    float* __restrict__ p_msg,
    float* __restrict__ p_ext,
    const int* __restrict__ have_ext,
    const int n_patch, const int B
) {
    const int k = blockIdx.x;
    const int b = blockIdx.y * blockDim.x + threadIdx.x;
    if (k >= n_patch || b >= B) return;
    PatchGraph pg;
    pg.n_patch = n_patch; pg.logF = p_logF; pg.active = p_active + b;
    pg.msg = p_msg + b; pg.ext = p_ext + b; pg.st = B;
    patch_update_one(&pg, k, have_ext[0]);
}

/* After a sweep: extrinsics exist from now on (until set_active resets). */
__global__ void patch_mark(int* have_ext) {
    if (blockIdx.x == 0 && threadIdx.x == 0) have_ext[0] = 1;
}
#endif

}  /* extern "C" */
