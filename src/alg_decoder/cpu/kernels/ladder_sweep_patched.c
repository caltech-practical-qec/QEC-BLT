/* The correlation-patched ladder sweep: `ladder_sweep_all_patched`, on the CSR
 * factor graph (ladder_graph.h) and its correlated pairs (patch.h PatchGraph,
 * addressed by the graph's wires: a chain end by its round, a one-round end by
 * its atom).
 *
 * A copy of ladder_sweep.c's sweep with the patches' hooks, each behind a
 * non-NULL PatchGraph. A separate translation unit on purpose: hooks inside
 * ladder_sweep.c would let -ffast-math re-optimize the unpatched sweep and move
 * its results, so a decode without patches stays the plain kernel bit for bit.
 *
 * The functions below repeat ladder_sweep.c's statements with the hooks
 * between them: keep the two in step.
 */

#include <math.h>
#include <string.h>

/* Every hook below is guarded on a wire's `patched` flag, set only under a
 * non-NULL PatchGraph with a pair active on the wire. A decode without patches
 * executes none of this unit but ladder_scratch_floats. */
#include "patch.h"

#include "ladder_graph.h"
#include "ladder_sweep_common.h"

/* The scratch both sweeps take, in floats: 7 per round (logP, evT, evR,
 * evT_common, evX_excl, fwd, bwd), 4 per member (lp, le, out_e, and
 * excl_messages' terms) and 1 per mechanism of the widest dummy (its edges'
 * messages); then the patched sweep's own: 2 per round (the patch weights on
 * "lost in" and "lost before" a round) and one per atom of a one-round wire.
 * The plain sweep reads the prefix. */
int ladder_scratch_floats(int max_rounds, int max_members, int max_dummy)
{
    return 9 * max_rounds + 4 * max_members + max_dummy + MAX_ANC_ATOMS;
}

/* One wire w of R >= 2 rounds starting at round r0: ladder_sweep.c's
 * sweep_chain, its temporal factors weighted by the wire's active patches. */
static void sweep_chain_patched(const LadderGraph *g, int w, int r0, int R,
                                const float *lam_chk, float *lam_lad, float *scratch,
                                const PatchGraph *pg)
{
    const int MR = g->max_rounds, MM = g->max_members;
    float *restrict logP = scratch, *restrict evT = scratch + MR;
    float *restrict evR = scratch + 2 * MR, *restrict evT_common = scratch + 3 * MR;
    float *restrict evX_excl = scratch + 4 * MR, *restrict fwd = scratch + 5 * MR;
    float *restrict bwd = scratch + 6 * MR, *restrict lp = scratch + 7 * MR;
    float *restrict le = lp + MM, *restrict out_e = lp + 2 * MM;
    float *restrict terms = lp + 3 * MM, *restrict own = lp + 4 * MM;
    /* the patch weights, after the plain sweep's scratch */
    float *restrict pw_c = own + g->max_dummy, *restrict pw_b = pw_c + MR;

    for (int i = 0; i < R; i++) {
        float p = g->round_P[r0 + i];
        logP[i] = logf(p > 0.0f ? p : 1e-30f);
    }

    /* an active patch weights its round's temporal factor (pw_c, pw_b) */
    const int patched = pg ? patch_ladder_in(pg, w, R, pw_c, pw_b) : 0;

    /* ---- leaf evidence ---- */
    for (int i = 0; i < R; i++) {
        evT_common[i] = 0.0f;
        evX_excl[i]   = 0.0f;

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

#define HAS_EXCL(i) (g->member_ptr[r0 + (i) + 1] > g->member_ptr[r0 + (i)])

    /* evT[1] additionally includes the init factor (-logP[0], weighted by the
     * patches on round 0: they see "lost in round 0" or not) and round 0's
     * exclusion evidence. */
    for (int i = 1; i < R; i++)
        evT[i] = evT_common[i];
    evT[1] += -(patched ? logP[0] + pw_c[0] : logP[0]) + (HAS_EXCL(0) ? evX_excl[0] : 0.0f);
    for (int i = 1; i < R; i++)
        evR[i] = HAS_EXCL(i) ? evX_excl[i] : 0.0f;

    if (patched) {
        /* ---- forward and backward, through the patched temporal factors ---- */
        fwd[1] = 0.0f;
        for (int i = 1; i < R - 1; i++)
            fwd[i + 1] = ptemp_to_T_ip1(evT[i] + fwd[i], evR[i], logP[i] + pw_c[i],
                                        pw_b[i]);
        bwd[R - 1] = plast_to_T(evR[R - 1], logP[R - 1] + pw_c[R - 1], pw_b[R - 1]);
        for (int i = R - 2; i >= 1; i--)
            bwd[i] = ptemp_to_T_i(evT[i + 1] + bwd[i + 1], evR[i], logP[i] + pw_c[i],
                                  pw_b[i]);
    } else {
    /* ---- forward pass ---- */
    fwd[1] = 0.0f;
    for (int i = 1; i < R - 1; i++)
        fwd[i + 1] = temporal_to_T_ip1(evT[i] + fwd[i], evR[i], logP[i]);

    /* ---- backward pass ---- */
    bwd[R - 1] = last_to_T(evR[R - 1], logP[R - 1]);
    for (int i = R - 2; i >= 1; i--)
        bwd[i] = temporal_to_T_i(evT[i + 1] + bwd[i + 1], evR[i], logP[i]);
    }

    /* ---- messages back to the mechanisms ---- */
    for (int i = 1; i < R; i++) {
        for (int k = g->common_ptr[r0 + i]; k < g->common_ptr[r0 + i + 1]; k++) {
            const float p = g->common_p[k];
            float lam_X = fwd[i] + bwd[i] + (evT[i] - common_to_t(g, k, lam_chk));
            lam_lad[g->common_mech[k]] = clip_f(hard_cond_to_mech(lam_X, p));
        }
    }

    for (int i = 0; i < R; i++) {
        if (!HAS_EXCL(i)) continue;

        int n_live = gather_members(g, r0 + i, lam_chk, lp, le);

        float lam_X;
        if (patched)
            lam_X = pchain_to_R(i, R, evT, fwd, bwd, logP, pw_c, pw_b, evX_excl[0]);
        else {
        if (i == 0)
            lam_X = fwd[1] + bwd[1] + (evT[1] - evX_excl[0]);
        else if (i < R - 1)
            lam_X = temporal_to_R(evT[i] + fwd[i], evT[i + 1] + bwd[i + 1], logP[i]);
        else
            lam_X = last_to_R(evT[R - 1] + fwd[R - 1], logP[R - 1]);
        }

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

    /* ---- correlation patches: each patched round's temporal factor -> pi_g ---- */
    if (patched)
        patch_chain_out(pg, w, R, evT, fwd, bwd, evR, logP, pw_c, pw_b);
}

/* One wire w of one round r: ladder_sweep.c's sweep_one_round, its exclusion's
 * priors the location model under the wire's active patches. A wire with no
 * member runs its patch steps alone: its location variable is its patches'. */
static void sweep_one_round_patched(const LadderGraph *g, int w, int r,
                                    const float *lam_chk, float *lam_lad, float *scratch,
                                    const PatchGraph *pg)
{
    const int MR = g->max_rounds, MM = g->max_members;
    float *restrict lp = scratch + 7 * MR, *restrict le = lp + MM;
    float *restrict out_e = lp + 2 * MM, *restrict terms = lp + 3 * MM;
    float *restrict own = lp + 4 * MM;
    /* the atoms' patch weights, after the plain sweep's scratch and pw_c / pw_b */
    float *restrict pw_lwa = own + g->max_dummy + 2 * MR;

    int n_live = gather_members(g, r, lam_chk, lp, le);
    float pw_lpe = 0.0f;
    const int patched = pg ? patch_atoms_in(pg, w, n_live, pw_lwa, lp, &pw_lpe) : 0;
    if (n_live <= 0) {
        if (patched)
            patch_atoms_out(pg, w, 0, pw_lwa, le);
        return;
    }

    float pe = g->round_p_empty[r];
    if (patched)
        excl_messages(0, 0.0f, lp, le, n_live, pw_lpe, out_e, NULL, terms);
    else if (n_live == 1)  /* one member: its prior factor (as ladder_sweep.c) */
        out_e[0] = prior_to_mech(g->member_p[g->member_ptr[r]]);
    else
        excl_messages(0, 0.0f, lp, le, n_live,
                      logf(pe > 0.0f ? pe : 1e-30f), out_e, NULL, terms);
    if (patched)
        patch_atoms_out(pg, w, n_live, pw_lwa, le);
    scatter_members(g, r, lam_chk, out_e, lam_lad, own);
}

/*
 * ladder_sweep_all_patched: ladder_sweep_all (ladder_sweep.c) with the correlation
 * patches of `pg` (NULL: none, the plain statements of this unit). scratch holds
 * ladder_scratch_floats(g->max_rounds, g->max_members, g->max_dummy) floats.
 */
void ladder_sweep_all_patched(const LadderGraph *g, const float *lam_chk,
                              float *lam_lad, float *scratch, const PatchGraph *pg)
{
    for (int w = 0; w < g->n_wire; w++) {
        const int r0 = g->round_ptr[w];
        const int R  = g->round_ptr[w + 1] - r0;
        if (R >= 2)
            sweep_chain_patched(g, w, r0, R, lam_chk, lam_lad, scratch, pg);
        else if (R == 1)
            sweep_one_round_patched(g, w, r0, lam_chk, lam_lad, scratch, pg);
    }
}


/* ── The patch steps relay_mem_impl calls (checkserial_bp.c) ───────────────── */

/* A cold start begins the patches' messages afresh. */
void ladder_patch_reset(const PatchGraph *pg) { patch_reset(pg); }

/* One flooding step: the factor -> endpoint messages from the previous sweep's
 * extrinsics, the patched sweep, then mark that extrinsics exist. */
void ladder_patch_step(const LadderGraph *g, const float *lam_chk, float *lam_lad,
                       float *scratch, const PatchGraph *pg)
{
    patch_update(pg);
    ladder_sweep_all_patched(g, lam_chk, lam_lad, scratch, pg);
    if (pg) pg->have_ext[0] = 1;
}

/* The same step as a test entry. With `pg` NULL it runs this file's plain
 * statements, which match ladder_sweep.c only to float rounding; a decode
 * without patches never takes this path. */
void ladder_patch_sweep(const LadderGraph *g, const float *lam_chk, float *lam_lad,
                        float *scratch, const PatchGraph *pg)
{
    ladder_patch_step(g, lam_chk, lam_lad, scratch, pg);
}
