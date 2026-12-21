/* The decoder's message rules: every message-passing equation, one text for the
 * CPU and the GPU.
 *
 * Every message-passing equation of the decoder is a function here, called by
 * both backends; the kernels keep only the schedule (which messages, in what
 * order, gathered and scattered over the graph).
 *
 * The equations, one function each, in log-likelihood ratios: LLRs are
 * log m(+1) / m(-1), +1 = not lost / not fired.
 *
 *   check factor -> variable   min-sum (`check_to_var`, `minsum_offset`) and
 *                              sum-product (`sp_phi`)
 *   temporal / last-round      the ladder's chain factors, plain and weighted by
 *                              the correlation patches' messages (`ptemp_*`)
 *   conditional error factors  the general (soft) conditional and its two limit
 *                              cases: the hard conditional (common / unique) and
 *                              the binary symmetric channel
 *   mutual exclusion           conditional and unconditional (`excl_messages`)
 *   correlation patch          the 3x3 two-wire factor, and the temporal factor's
 *                              and the location model's messages to its endpoints
 *
 * Probabilities enter through `log_f` / `log1m_f`, which return NEG_INF (read as
 * -inf by `logaddexp_f`) for log 0, so no rule depends on IEEE infinities under
 * -ffast-math.
 *
 * Included by ladder_sweep_common.h, patch.h, checkserial_bp.c and the CUDA
 * modules (gpu/kernels/cuda/sweep.cuh, check_min_sum.cuh, check_sum_product.cuh).
 * A CUDA module defines the qualifiers before including this file:
 *
 *   LADDER_INLINE    a small rule: `static inline` here, a forced-inline device
 *                    function there;
 *   LADDER_FN        the exclusion's messages: `static` here, a device function
 *                    there;
 *   LADDER_FAST_LOGF the sum-product transform's log: `logf` here, the check
 *                    kernels' `__logf` there.
 *
 * A change here changes both backends.
 *
 * Fixed-point hook: the GPU sweep's fixed-point section (gpu/kernels/cuda/
 * sweep.cuh, SWEEP_QUANT) defines LADDER_QUANT with LADDER_Q (a value rounded to
 * its word), LADDER_LSE_CORR (max*'s correction table) and LADDER_QCLIP (the
 * clip on its grid) before including this file. Then every rule's result passes
 * through LADDER_Q, `logaddexp_f` is max*, `log_f` / `log1m_f` are rounded and
 * `clip_f` clips on the grid. Otherwise LADDER_Q is the identity and the rules
 * compile as written.
 */
#ifndef LADDER_RULES_H
#define LADDER_RULES_H

#ifndef LADDER_FN
#include <math.h>
#define LADDER_INLINE static inline
/* unused in a unit that includes the rules for others (checkserial_bp.c): no warning */
#define LADDER_FN     static __attribute__((unused))
#endif
#ifndef LADDER_FAST_LOGF
#define LADDER_FAST_LOGF logf
#endif

/* The sweep's clip on the extrinsics it reads and the messages it computes;
 * gpu/kernels/sources.py SWEEP_LLR_MAX mirrors it. */
#define LLR_MAX      20.0f
#define NEG_INF      (-1e30f)

/* -- helpers -- */

#ifndef LADDER_Q
/* a value a rule returns or stores, as the backend keeps it: as it is */
#define LADDER_Q(x) (x)
#endif

#ifdef LADDER_QUANT
/* The hook's helpers (the header comment): the clip on the word's grid; max*,
 * the larger term plus the table's correction at their difference, both terms
 * and the result on the grid, an impossible term (NEG_INF) a flag; and the logs
 * of probabilities rounded to the grid. */
LADDER_INLINE float clip_f(float x)
{
    x = LADDER_Q(x);
    if (x >  LADDER_QCLIP) return  LADDER_QCLIP;
    if (x < -LADDER_QCLIP) return -LADDER_QCLIP;
    return x;
}

LADDER_INLINE float logaddexp_f(float a, float b)
{
    a = LADDER_Q(a);
    b = LADDER_Q(b);
    if (a <= NEG_INF) return b;
    if (b <= NEG_INF) return a;
    return LADDER_Q(fmaxf(a, b) + LADDER_LSE_CORR(fabsf(a - b)));
}

LADDER_INLINE float log_f(float p) { return p > 0.0f ? LADDER_Q(logf(p)) : NEG_INF; }
LADDER_INLINE float log1m_f(float p) { return p < 1.0f ? LADDER_Q(log1pf(-p)) : NEG_INF; }
#else
LADDER_INLINE float clip_f(float x)
{
    if (x >  LLR_MAX) return  LLR_MAX;
    if (x < -LLR_MAX) return -LLR_MAX;
    return x;
}

LADDER_INLINE float logaddexp_f(float a, float b)
{
    if (a <= NEG_INF) return b;
    if (b <= NEG_INF) return a;
    if (a >= b)
        return a + log1pf(expf(b - a));
    return b + log1pf(expf(a - b));
}

/* log p and log(1 - p), NEG_INF for log 0 */
LADDER_INLINE float log_f(float p) { return p > 0.0f ? logf(p) : NEG_INF; }
LADDER_INLINE float log1m_f(float p) { return p < 1.0f ? log1pf(-p) : NEG_INF; }
#endif

/* -- check factor -> variable ---------------------------------------------------
 * A check's message to one of its variables: the check's sign (its syndrome bit
 * times the other edges' signs) times a magnitude from the other edges' |v|. The
 * leave-one-out (the minimum, or the sum of phi, over the other edges) is the
 * schedule's, each backend's own loop. */

/* the message: sign (+-1) times the magnitude, scaled by alpha (normalized
 * min-sum; 1 for plain sum-product) */
LADDER_INLINE float check_to_var(float sign, float mag, float alpha)
{
    return sign * mag * alpha;
}

/* offset min-sum: the leave-one-out minimum less the offset, at least 0 */
LADDER_INLINE float minsum_offset(float min_excl, float offset)
{
    return fmaxf(min_excl - offset, 0.0f);
}

/* sum-product: phi(x) = -log tanh(x / 2), its own inverse, on x = |v| (or a sum of
 * phi) clamped at 1e-12 below and tanh at 1 - 2^-23 above; the magnitude is
 * phi(sum of the other edges' phi) */
LADDER_INLINE float sp_phi(float x)
{
    if (x < 1e-12f) x = 1e-12f;
    float t = tanhf(x * 0.5f);
    if (t > 0.99999988f) t = 0.99999988f;
    return -LADDER_FAST_LOGF(t);
}

/* -- ladder factor message equations ------------------------------------------
 * The log-domain message-passing equations of the ladder, one function each.
 */

/* temporal -> t_i      : logaddexp(lam_T_ip1 + lam_R, logP) - lam_R */
LADDER_INLINE float temporal_to_T_i(float lam_T_ip1, float lam_R, float logP)
{
    return LADDER_Q(logaddexp_f(lam_T_ip1 + lam_R, logP) - lam_R);
}

/* temporal -> t_{i+1}  : (lam_T_i + lam_R) - logaddexp(logP + lam_T_i, lam_R) */
LADDER_INLINE float temporal_to_T_ip1(float lam_T_i, float lam_R, float logP)
{
    return LADDER_Q((lam_T_i + lam_R) - logaddexp_f(logP + lam_T_i, lam_R));
}

/* temporal -> r_i      : logaddexp(lam_T_i + lam_T_ip1, 0) - logP - lam_T_i */
LADDER_INLINE float temporal_to_R(float lam_T_i, float lam_T_ip1, float logP)
{
    return LADDER_Q(logaddexp_f(lam_T_i + lam_T_ip1, 0.0f) - logP - lam_T_i);
}

/* last-rung -> r : -logP - lam_T   |   last-rung -> t : logP - lam_R
 * The last-rung factor enforces that a lost wire is lost once: configuration (1,1) carries
 * weight 0, so "never lost" is structurally forbidden and any valid configuration fires
 * exactly one r_i. */
LADDER_INLINE float last_to_R(float lam_T, float logP) { return LADDER_Q(-logP - lam_T); }
LADDER_INLINE float last_to_T(float lam_R, float logP) { return LADDER_Q( logP - lam_R); }

/* The temporal factor with its three configurations weighted by the correlation
 * patches' messages: la = log weight of "lost in this rung" (log P + rho(c)),
 * lb = of "lost before" (rho(b)), 0 = "not yet". With
 * la = logP and lb = 0 these are the plain temporal_to_* and last_to_* term for
 * term. */
LADDER_INLINE float ptemp_to_T_i(float lam_T_ip1, float lam_R, float la, float lb)
{
    return LADDER_Q(logaddexp_f(la, lam_T_ip1 + lam_R) - lb - lam_R);
}
LADDER_INLINE float ptemp_to_T_ip1(float lam_T_i, float lam_R, float la, float lb)
{
    return LADDER_Q((lam_T_i + lam_R) - logaddexp_f(la + lam_T_i, lb + lam_R));
}
LADDER_INLINE float ptemp_to_R(float lam_T_i, float lam_T_ip1, float la, float lb)
{
    return LADDER_Q(logaddexp_f(lb, lam_T_i + lam_T_ip1) - la - lam_T_i);
}
/* the last rung's factor F(r, t): "lost in it" and "lost before" only (a lost wire is lost once) */
LADDER_INLINE float plast_to_R(float lam_T, float la, float lb) { return LADDER_Q(lb - la - lam_T); }
LADDER_INLINE float plast_to_T(float lam_R, float la, float lb) { return LADDER_Q(la - lb - lam_R); }

/* -- prior factor ----------------------------------------------------------------
 * The prior factors (Pauli, all-round): F(e) = p on e = -1, 1 - p on e = +1.
 * Also an unconditional exclusion of ONE member (empty share 1 - p): the sweeps
 * call this for it. */

/* prior -> e : log(1 - p) - log p */
LADDER_INLINE float prior_to_mech(float p) { return LADDER_Q(log1m_f(p) - log_f(p)); }

/* -- conditional error factors -------------------------------------------------
 * The soft common and soft unique conditional error factors
 * F(e, X): e a loss mechanism, X its conditioning variable (a t node for a common
 * factor, a member's dummy node for a unique factor, or a hard member for the
 * binary symmetric channel), with
 *
 *     a = P(e = -1 | X = -1)        c = P(e = -1 | X = +1)
 *
 * so the table is a, 1 - a on X = -1 and c, 1 - c on X = +1. The general rule and
 * its two limit cases, each written so that it never takes log 0:
 *
 *   cond_to_mech / cond_to_var            the general (soft) conditional;
 *   hard_cond_to_mech / hard_cond_to_var  c = 0, the hard common / unique factor
 *                                         ("Common / Unique Conditional Error
 *                                         Probabilities": e fires only if X did);
 *   bsc_llr                               a = 1 - c, the binary symmetric channel
 *                                         (the same map both ways).
 *
 * The Pauli merge (`loss/soft_merge.py`) is the general rule restricted at the
 * call site: a loss edge of probability q merged with a Pauli of probability s
 * has a = xor_p(q, s) and c = s.
 */

/* the probability that exactly one of two independent events fires */
LADDER_INLINE float xor_p(float q, float s) { return q * (1.0f - s) + (1.0f - q) * s; }

/* general conditional -> e : logaddexp(log(1-a), log(1-c) + lam_X) - logaddexp(log a, log c + lam_X) */
LADDER_INLINE float cond_to_mech(float lam_X, float a, float c)
{
    return LADDER_Q(logaddexp_f(log1m_f(a), log1m_f(c) + lam_X)
                  - logaddexp_f(log_f(a), log_f(c) + lam_X));
}

/* general conditional -> X : logaddexp(log(1-c) + lam_e, log c) - logaddexp(log a, log(1-a) + lam_e) */
LADDER_INLINE float cond_to_var(float lam_e, float a, float c)
{
    return LADDER_Q(logaddexp_f(log1m_f(c) + lam_e, log_f(c))
                  - logaddexp_f(log_f(a), log1m_f(a) + lam_e));
}

/* hard conditional (c = 0) -> e : logaddexp(log(1-a), lam_X) - log a */
LADDER_INLINE float hard_cond_to_mech(float lam_X, float a)
{
    return LADDER_Q(logaddexp_f(log1m_f(a), lam_X) - log_f(a));
}

/* hard conditional (c = 0) -> X : lam_e - logaddexp(log a, log(1-a) + lam_e) */
LADDER_INLINE float hard_cond_to_var(float lam_e, float a)
{
    return LADDER_Q(lam_e - logaddexp_f(log_f(a), log1m_f(a) + lam_e));
}

/* binary symmetric channel (a = 1 - c), either way :
 * logaddexp(log(1-c) + lam, log c) - logaddexp(log c + lam, log(1-c)) */
LADDER_INLINE float bsc_llr(float lam, float c)
{
    return LADDER_Q(logaddexp_f(log1m_f(c) + lam, log_f(c))
                  - logaddexp_f(log_f(c) + lam, log1m_f(c)));
}

/*
 * Mutual-exclusion factor over n live members.
 *
 * lam_X : extrinsic from the conditioning ladder variable r_j; pass have_X=0 for the
 *         UNCONDITIONAL (one-round wire) variant.
 * log_p[k]  : log P(e_k = -1 | X = -1)   for k in [0, n)
 * lam_e[k]  : extrinsic from mechanism e_k
 * out_e[k]  : message to e_k              (written)
 * *out_X    : message to X                (written iff have_X)
 * terms     : the caller's scratch of n floats
 *
 * Low degree (a few members), so the leave-one-out sums are enumerated
 * explicitly rather than computed as total minus own.
 *
 * A conditional exclusion of ONE member (empty share 1 - p) is the hard conditional
 * factor at a = p: the sweeps call hard_cond_to_var / hard_cond_to_mech for it; an
 * unconditional one is the prior factor at p (prior_to_mech).
 */
LADDER_FN void excl_messages(int have_X, float lam_X,
                             const float *log_p, const float *lam_e, int n,
                             float log_p_empty, float *out_e, float *out_X, float *terms)
{
    for (int k = 0; k < n; k++)
        terms[k] = LADDER_Q(log_p[k] - lam_e[k]);

    for (int m = 0; m < n; m++) {
        float others = NEG_INF;
        for (int k = 0; k < n; k++)
            if (k != m) others = logaddexp_f(others, terms[k]);
        float base = have_X ? logaddexp_f(lam_X, log_p_empty) : log_p_empty;
        out_e[m] = LADDER_Q(logaddexp_f(base, others) - log_p[m]);
    }
    if (have_X && out_X) {
        float all = NEG_INF;
        for (int k = 0; k < n; k++)
            all = logaddexp_f(all, terms[k]);
        *out_X = LADDER_Q(-logaddexp_f(log_p_empty, all));
    }
}

/* -- correlation patch (patch.h walks the graph) ---------------------------------
 * Each endpoint is a three-state variable: 0 lost before g, 1 at g (in g's cell),
 * 2 after; messages are unnormalized log weights per state. */

/* the 3x3 factor log F~ -> one endpoint, state s: logsumexp_t (f_t + x_t), with
 * f_t = log F~ at (s, t) seen from this endpoint and x the other endpoint's
 * extrinsic */
LADDER_INLINE float corr_to_endpoint(float f0, float f1, float f2,
                                     float x0, float x1, float x2)
{
    float m = NEG_INF;
    m = logaddexp_f(m, f0 + x0);
    m = logaddexp_f(m, f1 + x1);
    return logaddexp_f(m, f2 + x2);
}

/* rung j's weighted temporal factor -> its endpoint pi_g: the weights of its three
 * configurations from its other incoming messages, lam_T (from t_j), lam_T_ip1
 * (from t_{j+1}; unread on the last rung, where "not yet" is impossible), lam_R
 * (from r_j), lc (log P_j and the rung's other endpoints' "in g's cell" weights)
 * and lb (their "before" weights):
 *   before = lam_R + lb, at = lc + lam_T, after = lam_T_ip1 + lam_T + lam_R */
LADDER_INLINE float ptemp_to_pi_before(float lam_R, float lb) { return LADDER_Q(lam_R + lb); }
LADDER_INLINE float ptemp_to_pi_at(float lam_T, float lc) { return LADDER_Q(lc + lam_T); }
LADDER_INLINE float ptemp_to_pi_after(float lam_T, float lam_T_ip1, float lam_R)
{
    return LADDER_Q(lam_T_ip1 + lam_T + lam_R);
}
/* rung 0's factor is the chain's init factor F(t_1): "before" impossible, at =
 * log P_0 + oc (the rung's other endpoints' weights), after = the message into it
 * from t_1 (lam_T1) plus its own "at" weight la0 */
LADDER_INLINE float pinit_to_pi_at(float logP0, float oc) { return LADDER_Q(logP0 + oc); }
LADDER_INLINE float pinit_to_pi_after(float lam_T1, float la0) { return LADDER_Q(lam_T1 + la0); }

/* a lost one-round wire's location-model exclusion -> atom t: the atom's weight
 * ls (its share of the loss, with its patches' weights) with its member unfired,
 * log(1 - q), or fired, log q less the member's extrinsic le */
LADDER_INLINE float excl_to_atom(float ls, float lq, float lq1, float le)
{
    return logaddexp_f(ls + lq1, ls + lq - le);
}

#endif  /* LADDER_RULES_H */
