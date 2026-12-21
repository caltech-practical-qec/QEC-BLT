/* The C ladder sweeps' static helpers: a round's members gathered from and
 * scattered to the factor graph (ladder_graph.h), on the message rules of
 * ladder_rules.h.
 *
 * Included by ladder_sweep.c and ladder_sweep_patched.c, each with its own copy
 * of every static: the two compile apart, so the patches' hooks cannot change
 * how the plain sweep is optimized.
 */
#ifndef LADDER_SWEEP_COMMON_H
#define LADDER_SWEEP_COMMON_H

#include "ladder_graph.h"
#include "ladder_rules.h"

/* -- a round's members on the factor graph ------------------------------------ */

/* The message common k sends its t node: the hard common factor's hard_cond_to_var. */
static inline float common_to_t(const LadderGraph *g, int k, const float *lam_chk)
{
    const float p = g->common_p[k];
    return hard_cond_to_var(lam_chk[g->common_mech[k]], p);
}

/* Whether member m is one mechanism at member_mech_p = 1: the mechanism is the
 * member node itself, with no unique factor between them. */
static inline int plain_member(const LadderGraph *g, int m)
{
    const int j = g->member_mech_ptr[m];
    return g->member_mech_ptr[m + 1] - j == 1 && g->member_mech_p[j] == 1.0f;
}

/* The message mechanism edge j (an entry of member_mechs) sends its dummy
 * node: the hard unique factor's hard_cond_to_var at member_mech_p. */
static inline float edge_to_dummy(const LadderGraph *g, int j, const float *lam_chk)
{
    const float a = g->member_mech_p[j];
    return hard_cond_to_var(lam_chk[g->member_mechs[j]], a);
}

/* Round r's members, in order: their log priors into lp, their extrinsics into
 * le (a plain member's mechanism's, a dummy's sum over its edges). Returns how
 * many. */
static inline int gather_members(const LadderGraph *g, int r, const float *lam_chk,
                                 float *lp, float *le)
{
    int n_live = 0;
    for (int m = g->member_ptr[r]; m < g->member_ptr[r + 1]; m++) {
        float pv = g->member_p[m];
        lp[n_live] = logf(pv > 0.0f ? pv : 1e-30f);
        if (plain_member(g, m)) {
            le[n_live] = lam_chk[g->member_mechs[g->member_mech_ptr[m]]];
        } else {
            float s = 0.0f;
            for (int j = g->member_mech_ptr[m]; j < g->member_mech_ptr[m + 1]; j++)
                s += edge_to_dummy(g, j, lam_chk);
            le[n_live] = s;
        }
        n_live++;
    }
    return n_live;
}

/* Write round r's members' out-messages: out_e[k] is the exclusion's message
 * to member k. A plain member's mechanism takes it as is; a dummy passes it on
 * to each of its mechanisms with its other edges' messages added (own[] holds
 * them, max_dummy floats of scratch). */
static void scatter_members(const LadderGraph *g, int r, const float *lam_chk,
                            const float *out_e, float *lam_lad, float *own)
{
    for (int m = g->member_ptr[r], k = 0; m < g->member_ptr[r + 1]; m++, k++) {
        const int j0 = g->member_mech_ptr[m], j1 = g->member_mech_ptr[m + 1];
        if (plain_member(g, m)) {
            lam_lad[g->member_mechs[j0]] = clip_f(out_e[k]);
            continue;
        }
        for (int j = j0; j < j1; j++)
            own[j - j0] = edge_to_dummy(g, j, lam_chk);
        for (int j = j0; j < j1; j++) {
            float lam_d = out_e[k];
            for (int i = j0; i < j1; i++)
                if (i != j) lam_d += own[i - j0];
            const float a = g->member_mech_p[j];
            lam_lad[g->member_mechs[j]] = clip_f(hard_cond_to_mech(lam_d, a));
        }
    }
}

#endif  /* LADDER_SWEEP_COMMON_H */
