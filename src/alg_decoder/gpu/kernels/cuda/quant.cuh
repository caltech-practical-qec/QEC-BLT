/* Fixed-point messages, emulated in float (`kernels/quant.py`): the rounding
 * the relay's check and variable kernels apply under `#ifdef QUANT_STEP`.
 * First in a relay's per-graph module when it is built with a `MessageQuant`
 * (`sources.relay_source`), which also sets QUANT_STEP and QUANT_POST_STEP (one
 * level of the message and of the posterior word, in LLR), QUANT_MSG_MAX and
 * QUANT_POST_MAX (their largest magnitudes), QUANT_LIVE_MAX (the largest live
 * prior) and QUANT_PIN.
 *
 * A value at or above QUANT_PIN is a pin (a deleted mechanism's posterior,
 * 1e20), not a number of the grid: QUANT_GRID leaves it, a stored message or
 * posterior then saturates at its word's top level, and a variable-to-check
 * value keeps it (the mechanism stays deleted from its checks). Each macro
 * reads its argument more than once: pass a variable. */
#define QUANT_GRID(x, step) \
    (fabsf(x) >= QUANT_PIN ? (x) : (step) * rintf((x) / (step)))
#define QUANT_CLAMP(x, m) fminf(fmaxf((x), -(m)), (m))
/* a check-to-variable message as stored */
#define QUANT_MSG(x) QUANT_CLAMP(QUANT_GRID(x, QUANT_STEP), QUANT_MSG_MAX)
/* the variable-to-check value a check reads */
#define QUANT_V2C(x) (fabsf(x) >= QUANT_PIN ? (x) : QUANT_MSG(x))
/* a posterior, and the relay's per-iteration bias */
#define QUANT_POST(x) QUANT_CLAMP(QUANT_GRID(x, QUANT_POST_STEP), QUANT_POST_MAX)
/* a live prior */
#define QUANT_PRIOR(x) QUANT_CLAMP(QUANT_GRID(x, QUANT_POST_STEP), QUANT_LIVE_MAX)
