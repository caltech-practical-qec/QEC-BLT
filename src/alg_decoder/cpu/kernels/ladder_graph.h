/* The ladder factor graph as the CPU sweep reads it: `LadderGraph`.
 *
 * The CSR arrays of the decoder's factor graph (loss/graph.py `FactorGraph`),
 * restricted to one shot's trimmed view, mechanism indices in its columns:
 *
 *   wire w     rounds  round_ptr[w] .. round_ptr[w+1]-1
 *   round r    commons common_ptr[r] .. common_ptr[r+1]-1   (common_mech, common_p)
 *              members member_ptr[r] .. member_ptr[r+1]-1   (member_p)
 *   member m   mechanisms member_mech_ptr[m] .. member_mech_ptr[m+1]-1
 *                         (member_mechs, member_mech_p: 1 for a plain member)
 *
 * A wire of two or more rounds is a t/r chain; a one-round wire is an
 * unconditional exclusion over its round's members. A round may hold any
 * number of commons, and a member any number of mechanisms (a dummy); a
 * column is on one node at most. ladder_graph.py mirrors the struct as a ctypes
 * Structure: the field order must match, or every later pointer is misread.
 *
 * The sweep's scratch is the caller's (`ladder_scratch_floats`), so the graph
 * has no layout limit of its own.
 */
#ifndef LADDER_GRAPH_H
#define LADDER_GRAPH_H

/* Version of the layouts of this struct, of PatchGraph and of the ladder
 * entries' arguments, checked against checkserial_bp.py's value at load: bump
 * both on any change, so a stale build is refused. */
#define LADDER_GRAPH_ABI 3

typedef struct LadderGraph {
    int          n_wire;
    int          max_rounds;       /* most rounds of one wire: the scratch's widths */
    int          max_members;      /* most members of one round */
    int          max_dummy;        /* most mechanisms of one member */
    const int   *round_ptr;        /* [n_wire + 1] */
    const float *round_P;          /* [n_round] P(round | wire lost) */
    const float *round_p_empty;    /* [n_round] P(no member | round) */
    const int   *common_ptr;       /* [n_round + 1] */
    const int   *common_mech;      /* [n_common] column */
    const float *common_p;         /* [n_common] firing probability */
    const int   *member_ptr;       /* [n_round + 1] */
    const float *member_p;         /* [n_member] P(member | round) */
    const int   *member_mech_ptr;  /* [n_member + 1] */
    const int   *member_mechs;     /* [n_member_mech] column */
    const float *member_mech_p;    /* [n_member_mech] P(mechanism | member) */
} LadderGraph;

/* Floats of scratch both sweeps need for a graph whose widest wire has
 * `max_rounds` rounds, widest round `max_members` members and widest member
 * `max_dummy` mechanisms (laid out in ladder_sweep_patched.c). */
int ladder_scratch_floats(int max_rounds, int max_members, int max_dummy);

/* The layout version this build reads. */
int ladder_graph_abi(void);

/* ladder_sweep.c: one full ladder-side pass over every wire of `g`. */
void ladder_sweep_all(const LadderGraph *g, const float *lam_chk, float *lam_lad,
                      float *scratch);

#endif  /* LADDER_GRAPH_H */
