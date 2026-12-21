/* Ladder sweep for the CPU check-serial kernel: `ladder_sweep_all`, on the
 * CSR factor graph (ladder_graph.h).
 *
 * The helpers are ladder_sweep_common.h's and the message rules ladder_rules.h's,
 * shared with the CUDA sweep (gpu/kernels/cuda/sweep.cuh), which runs the
 * patched copy's statements. Every message is a rule of ladder_rules.h, applied
 * to the general ladder as loss/graph.py builds it:
 *
 *   - a t node's commons, any number, each at its own common_p: the t node's
 *     evidence is the sum of their messages, and each common's out-message
 *     leaves out only its own (the plain variable-node rule);
 *   - a member that is one mechanism at member_mech_p = 1 is the mechanism
 *     itself (`plain_member`): its fast path has no unique factor;
 *   - any other member is a dummy node joined to each of its mechanisms by a
 *     unique factor at member_mech_p (hard_cond_to_var in, hard_cond_to_mech out).
 *   - a round with ONE member runs no exclusion: its factor is the hard
 *     conditional r -> member at a = member_p (hard_cond_to_var in,
 *     hard_cond_to_mech out), equal to the exclusion when its empty share is
 *     1 - a. Rounds of two or more members run the exclusion (excl_messages).
 *     Likewise a one-round wire of one member uses the member's prior factor
 *     (prior_to_mech), except under an active patch (the patched sweep).
 *
 * Under -ffast-math a change to surrounding statements can reassociate the CSR
 * loops' sums by a float32 ulp or two and move decodes.
 *
 * A mechanism on several ladder nodes reaches the sweep as one column per
 * node: the sweep never sees a column twice.
 */

#include <math.h>
#include <string.h>

#include "ladder_graph.h"
#include "ladder_sweep_common.h"

int ladder_graph_abi(void)
{
    return LADDER_GRAPH_ABI;
}

/* One wire of R >= 2 rounds starting at round r0: the two-pass sweep of its
 * t/r chain, its commons and its rounds' conditional exclusions. */
static void sweep_chain(const LadderGraph *g, int r0, int R, const float *lam_chk,
                        float *lam_lad, float *scratch)
{
    /* `restrict`: the scratch's pieces overlap nothing else. */
    const int MR = g->max_rounds, MM = g->max_members;
    float *restrict logP = scratch, *restrict evT = scratch + MR;
    float *restrict evR = scratch + 2 * MR, *restrict evT_common = scratch + 3 * MR;
    float *restrict evX_excl = scratch + 4 * MR, *restrict fwd = scratch + 5 * MR;
    float *restrict bwd = scratch + 6 * MR, *restrict lp = scratch + 7 * MR;
    float *restrict le = lp + MM, *restrict out_e = lp + 2 * MM;
    float *restrict terms = lp + 3 * MM, *restrict own = lp + 4 * MM;

    for (int i = 0; i < R; i++) {
        float p = g->round_P[r0 + i];
        logP[i] = logf(p > 0.0f ? p : 1e-30f);
    }

    /* ---- leaf evidence ---- */
    for (int i = 0; i < R; i++) {
        evT_common[i] = 0.0f;
        evX_excl[i]   = 0.0f;

        /* every common of the round sits on its t node (loss/graph.py refuses
         * one on a wire's first round, which has none) */
        for (int k = g->common_ptr[r0 + i]; k < g->common_ptr[r0 + i + 1]; k++)
            evT_common[i] += common_to_t(g, k, lam_chk);

        int n_live = gather_members(g, r0 + i, lam_chk, lp, le);
        if (n_live == 1) {
            /* one member: the exclusion is the hard conditional r -> member at
             * a = member_p (its empty share is 1 - a by construction) */
            evX_excl[i] = hard_cond_to_var(le[0], g->member_p[g->member_ptr[r0 + i]]);
        } else if (n_live) {
            float pe = g->round_p_empty[r0 + i], to_X = 0.0f;
            /* message to the conditioning variable needs no lam_X */
            excl_messages(1, 0.0f, lp, le, n_live,
                          logf(pe > 0.0f ? pe : 1e-30f), out_e, &to_X, terms);
            evX_excl[i] = to_X;
        }
    }

    /* A round has an exclusion iff it has members. */
#define HAS_EXCL(i) (g->member_ptr[r0 + (i) + 1] > g->member_ptr[r0 + (i)])

    /* evT is defined on i = 1 .. R-1 (t_1 is redundant with t_2 and
     * eliminated). evT[1] also includes the init factor (-logP[0]) and round
     * 0's exclusion evidence, since round 0 conditions on t_1's slot. */
    for (int i = 1; i < R; i++)
        evT[i] = evT_common[i];
    evT[1] += -logP[0] + (HAS_EXCL(0) ? evX_excl[0] : 0.0f);
    for (int i = 1; i < R; i++)
        evR[i] = HAS_EXCL(i) ? evX_excl[i] : 0.0f;

    /* ---- forward pass ---- */
    fwd[1] = 0.0f;
    for (int i = 1; i < R - 1; i++)
        fwd[i + 1] = temporal_to_T_ip1(evT[i] + fwd[i], evR[i], logP[i]);

    /* ---- backward pass ---- */
    bwd[R - 1] = last_to_T(evR[R - 1], logP[R - 1]);
    for (int i = R - 2; i >= 1; i--)
        bwd[i] = temporal_to_T_i(evT[i + 1] + bwd[i + 1], evR[i], logP[i]);

    /* ---- messages back to the mechanisms ---- */
    for (int i = 1; i < R; i++) {
        for (int k = g->common_ptr[r0 + i]; k < g->common_ptr[r0 + i + 1]; k++) {
            /* the t node's belief without this common's own message */
            const float p = g->common_p[k];
            float lam_X = fwd[i] + bwd[i] + (evT[i] - common_to_t(g, k, lam_chk));
            lam_lad[g->common_mech[k]] = clip_f(hard_cond_to_mech(lam_X, p));
        }
    }

    for (int i = 0; i < R; i++) {
        if (!HAS_EXCL(i)) continue;

        int n_live = gather_members(g, r0 + i, lam_chk, lp, le);

        float lam_X;
        if (i == 0)
            lam_X = fwd[1] + bwd[1] + (evT[1] - evX_excl[0]);
        else if (i < R - 1)
            lam_X = temporal_to_R(evT[i] + fwd[i], evT[i + 1] + bwd[i + 1], logP[i]);
        else
            lam_X = last_to_R(evT[R - 1] + fwd[R - 1], logP[R - 1]);

        if (n_live == 1) {
            /* one member: the hard conditional r -> member (as in the leaf pass) */
            out_e[0] = hard_cond_to_mech(lam_X, g->member_p[g->member_ptr[r0 + i]]);
        } else {
            float pe = g->round_p_empty[r0 + i];
            excl_messages(1, lam_X, lp, le, n_live,
                          logf(pe > 0.0f ? pe : 1e-30f), out_e, NULL, terms);
        }
        scatter_members(g, r0 + i, lam_chk, out_e, lam_lad, own);
    }
#undef HAS_EXCL
}

/* One wire of one round r: the UNCONDITIONAL exclusion over its members (a
 * lost wire whose loss has no t/r chain to sit on). */
static void sweep_one_round(const LadderGraph *g, int r, const float *lam_chk,
                            float *lam_lad, float *scratch)
{
    const int MR = g->max_rounds, MM = g->max_members;
    float *restrict lp = scratch + 7 * MR, *restrict le = lp + MM;
    float *restrict out_e = lp + 2 * MM, *restrict terms = lp + 3 * MM;
    float *restrict own = lp + 4 * MM;

    int n_live = gather_members(g, r, lam_chk, lp, le);
    if (n_live <= 0) return;

    if (n_live == 1) {
        /* one member: the unconditional exclusion is its prior factor at member_p
         * (empty share 1 - member_p by construction) */
        out_e[0] = prior_to_mech(g->member_p[g->member_ptr[r]]);
    } else {
        float pe = g->round_p_empty[r];
        excl_messages(0, 0.0f, lp, le, n_live,
                      logf(pe > 0.0f ? pe : 1e-30f), out_e, NULL, terms);
    }
    scatter_members(g, r, lam_chk, out_e, lam_lad, own);
}

/*
 * ladder_sweep_all: one full ladder-side pass over every wire of `g`: a wire
 * of two or more rounds runs its chain's two-pass sweep, a one-round wire its
 * unconditional exclusion. Each wire writes only its own columns. Also
 * exported for tests.
 *
 * lam_chk[col] is the mechanism->ladder extrinsic (total belief minus the
 * ladder's own message). lam_lad[col] is written for every column on a
 * ladder node: the commons and the members' mechanisms. scratch holds
 * ladder_scratch_floats(g->max_rounds, g->max_members, g->max_dummy) floats.
 */
void ladder_sweep_all(const LadderGraph *g, const float *lam_chk, float *lam_lad,
                      float *scratch)
{
    for (int w = 0; w < g->n_wire; w++) {
        const int r0 = g->round_ptr[w];
        const int R  = g->round_ptr[w + 1] - r0;
        if (R >= 2)
            sweep_chain(g, r0, R, lam_chk, lam_lad, scratch);
        else if (R == 1)
            sweep_one_round(g, r0, lam_chk, lam_lad, scratch);
    }
}
