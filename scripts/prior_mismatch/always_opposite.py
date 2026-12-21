"""
The random readout of earlier work ("always opposite") against ours
(erase-determined), under the decoder, on paired shots.

The rules differ only at the Z memory's final data readouts: always-opposite holds the
readout flip phi at every loss location of the atom, at p = 1/2; ours holds it at the
atom's late locations only. Arm AO decodes with arm B's priors and, in a shot holding a
loss of such an atom, phi's column open at the always-opposite prior; any other shot
decodes as arm B.

Phases, on the point `--tag`, `--basis`, `--per`: build (the always-opposite map and
the point's table), select (shots with such a loss), anchor, decode, ml, summary (AO
against B); pool and rules (every point, to data/always_opposite*.json).

Writes under runs/prior_mismatch/always_opposite/: maps/<basis>_<structure>.npz and
<tag>/<point>/ (table.npz, select/, <cascade>/arm_AO/, <cascade>/summary*.json).

    python scripts/prior_mismatch/always_opposite.py build --basis Z --per 0.002
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import stim

from scripts.prior_mismatch import (
    decode,
    fallback,
    oracle,
    oracle_arms,
    points,
    score,
    truth,
)

Array = npt.NDArray[Any]
AO = "AO"


def ao_root(args: argparse.Namespace) -> Path:
    """The point's directory of this study."""
    root: Path = points.ROOT / "always_opposite" / args.tag
    return root / points.tag(args.basis, args.per)


def _circuit(args: argparse.Namespace) -> stim.Circuit:
    return stim.Circuit.from_file(
        str(points.dem_dir(args.basis, args.per) / "noisy_circuit.stim")
    )


def ao_context(args: argparse.Namespace) -> Any:
    """
    The point's context under the always-opposite rule.

    Its map is built once per circuit structure.
    """
    from alg_decoder.dem_tools.circuit_to_map import circuit_to_map, loss_dems
    from alg_decoder.dem_tools.circuit_to_map.circuit import flatten, structure_hash
    from alg_decoder.dem_tools.circuit_to_map.dem_map import DemMap
    from alg_decoder.dem_tools.context import detector_check_types
    from alg_decoder.dem_tools.map_to_context import map_to_context

    circuit = _circuit(args)
    path = (
        points.ROOT
        / "always_opposite"
        / "maps"
        / f"{args.basis}_{structure_hash(flatten(circuit))[:16]}.npz"
    )
    if path.is_file():
        m = DemMap.load(path)
    else:
        every = frozenset(range(circuit.num_measurements))
        orig = loss_dems.erased_readouts
        loss_dems.erased_readouts = lambda flat: (
            every
        )  # every lost readout: the conjugate-basis reset
        try:
            m = circuit_to_map(
                circuit, lost_readout="erase_determined", n_workers=args.workers
            )
        finally:
            loss_dems.erased_readouts = orig
        path.parent.mkdir(parents=True, exist_ok=True)
        m.save(path)
    ctx = map_to_context(m, circuit)
    ctx.det_check_type = detector_check_types(circuit)
    return ctx


def _columns(ctx: Any) -> list[int]:
    """Every column as an int: its detectors, then its observables after them."""
    H, L, n_det = ctx.H_csr.tocsc(), ctx.L_csr.tocsc(), int(ctx.num_detectors)
    out = []
    for j in range(H.shape[1]):
        v = 0
        for d in H.indices[H.indptr[j] : H.indptr[j + 1]]:
            v ^= 1 << int(d)
        for o in L.indices[L.indptr[j] : L.indptr[j + 1]]:
            v ^= 1 << (n_det + int(o))
        out.append(v)
    return out


def _rank(vs: list[int]) -> int:
    rows: dict[int, int] = {}
    for v in vs:
        while v and v.bit_length() - 1 in rows:
            v ^= rows[v.bit_length() - 1]
        if v:
            rows[v.bit_length() - 1] = v
    return len(rows)


def _mechs(ctx: Any, loc: int) -> list[int]:
    return [
        int(k)
        for k in ctx.mech_of_edge[ctx.loc_mech_start[loc] : ctx.loc_mech_end[loc]]
    ]


def run_build(args: argparse.Namespace) -> None:
    """The always-opposite context, its checks against the point's, and the table."""
    std = points.load_context(points.dem_dir(args.basis, args.per))
    ao = ao_context(args)
    P = int(std.num_mech_pauli)
    if int(ao.num_mech_pauli) != P or not np.array_equal(std.loc_meas, ao.loc_meas):
        raise SystemExit(
            "[build] the always-opposite context has other Pauli mechanisms "
            "or locations"
        )
    cs, ca = _columns(std), _columns(ao)
    if cs[:P] != ca[:P] or not np.array_equal(std.pauli_llr, ao.pauli_llr):
        raise SystemExit("[build] the Pauli columns differ")
    n_loc = len(std.loc_meas)
    moved = [
        lo
        for lo in range(n_loc)
        if sorted(cs[P + k] for k in _mechs(std, lo))
        != sorted(ca[P + k] for k in _mechs(ao, lo))
    ]
    wires = sorted({int(std.loc_meas[lo]) for lo in moved})
    det = truth.Detectors.of(_circuit(args))
    n_det = int(std.num_detectors)
    flip = {m: 0 for m in wires}
    for i, recs in enumerate(det.records):
        for r in recs:
            if r in flip:
                flip[r] ^= (
                    1 << i
                )  # detectors first, then the observables: bit n_det + o
    phi_col, ao_llr, locs, loc_wire, loc_case3 = [], [], [], [], []
    for w, m in enumerate(wires):
        ls = np.flatnonzero(std.loc_meas == m)
        common = set.intersection(*(set(_mechs(ao, int(lo))) for lo in ls))
        hit = [k for k in common if ca[P + k] == flip[m]]
        mine = [
            k
            for k in range(len(std.mech_meas))
            if int(std.mech_meas[k]) == m and cs[P + k] == flip[m]
        ]
        if len(hit) != 1 or len(mine) != 1:
            raise SystemExit(
                f"[build] readout {m}: phi is not one column of every location "
                f"({hit}, ours {mine})"
            )
        phi_col.append(mine[0])
        ao_llr.append(float(ao.cond_llr[hit[0]]))
        for lo in ls:
            lo = int(lo)
            ours = [cs[P + k] for k in _mechs(std, lo)]
            theirs = [ca[P + k] for k in _mechs(ao, lo)]
            if _rank(ours + [flip[m]]) != _rank(theirs) or _rank(
                ours + theirs + [flip[m]]
            ) != _rank(theirs):
                raise SystemExit(
                    f"[build] location {lo}: the always-opposite span "
                    "is not ours plus phi"
                )
            locs.append(lo)
            loc_wire.append(w)
            loc_case3.append(mine[0] not in _mechs(std, lo))
    out = ao_root(args)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "table.npz",
        wire_meas=np.array(wires, np.int64),
        phi_col=np.array(phi_col, np.int64),
        ao_llr=np.array(ao_llr, np.float32),
        locs=np.array(locs, np.int64),
        loc_wire=np.array(loc_wire, np.int64),
        loc_case3=np.array(loc_case3, bool),
    )
    print(
        f"[build] {args.basis} {args.per}: {len(moved)} locations of {len(wires)} "
        f"readouts differ ({sum(loc_case3)} case 3, {n_det} detectors); "
        f"phi's prior there: LLR {min(ao_llr, default=0):.4g} "
        f"to {max(ao_llr, default=0):.4g}",
        flush=True,
    )


def _table(args: argparse.Namespace) -> dict[str, Array]:
    return dict(np.load(ao_root(args) / "table.npz"))


def _blocks(args: argparse.Namespace) -> list[Path]:
    lo, hi = oracle_arms._block_range(args.block_range)
    return [
        p
        for p in sorted(oracle_arms.root(args).glob("block_*.npz"))
        if lo <= int(p.stem.split("_")[1]) < hi
    ]


def run_select(args: argparse.Namespace) -> None:
    """Per block, the shots holding a loss of an atom of a final data readout."""
    tab = _table(args)
    wire_of = dict(zip(tab["locs"].tolist(), tab["loc_wire"].tolist(), strict=True))
    case3 = set(tab["locs"][tab["loc_case3"]].tolist())
    out = ao_root(args) / "select"
    out.mkdir(parents=True, exist_ok=True)
    n = sel = c3 = 0
    for path in _blocks(args):
        blk = np.load(path)
        ptr, locs = blk["loc_ptr"], blk["locs"]
        rows, any3 = [], []
        for s in range(len(ptr) - 1):
            mine = [int(lo) for lo in locs[ptr[s] : ptr[s + 1]] if int(lo) in wire_of]
            if mine:
                rows.append(s)
                any3.append(any(lo in case3 for lo in mine))
        np.savez(
            out / path.name, rows=np.array(rows, np.int64), case3=np.array(any3, bool)
        )
        n += len(ptr) - 1
        sel += len(rows)
        c3 += sum(any3)
    (out / "counts.json").write_text(
        json.dumps({"shots": n, "selected": sel, "case3": c3}, indent=1)
    )
    print(
        f"[select] {args.basis} {args.per}: {n} shots, {sel} hold such a loss "
        f"({sel / max(n, 1):.4%}), "
        f"{c3} a case-3 loss ({c3 / max(n, 1):.4%})",
        flush=True,
    )


def sub_block(blk: Any, rows: Array) -> dict[str, Array]:
    """
    The shots `rows` of a block as a block of their own.

    The input `decode.decode_blocks` takes.
    """
    rows = np.asarray(rows, np.int64)
    out = {k: blk[k][rows] for k in ("det", "lost", "obs")}
    return out | oracle.Block.load(blk).select(rows).arrays()


def opener(subs: list[dict[str, Array]], tab: dict[str, Array], n_pauli: int) -> Any:
    """
    `decode_blocks`' `turn_on`.

    Each shot's lost atoms' phi open at the always-opposite prior.
    """
    wire_of = dict(zip(tab["locs"].tolist(), tab["loc_wire"].tolist(), strict=True))

    def turn_on(b: int, idx: list[int], llr: Array) -> Array:
        ptr, locs = subs[b]["loc_ptr"], subs[b]["locs"]
        for row, i in enumerate(idx):
            for lo in locs[ptr[i] : ptr[i + 1]]:
                w = wire_of.get(int(lo))
                if w is not None:
                    llr[row, n_pauli + int(tab["phi_col"][w])] = tab["ao_llr"][w]
        return llr

    return turn_on


def _decoder(args: argparse.Namespace) -> decode.ArmDecoder:
    ctx = points.load_context(points.dem_dir(args.basis, args.per))
    return decode.ArmDecoder(ctx, oracle_arms.cascade_cfg(args, oracle_arm=True))


def _decode(
    dec: decode.ArmDecoder,
    subs: list[dict[str, Array]],
    tab: dict[str, Array],
    args: argparse.Namespace,
    open_phi: bool = True,
) -> list[dict[str, Array]]:
    on = opener(subs, tab, int(dec.ctx.num_mech_pauli)) if open_phi else None
    return decode.decode_blocks(
        dec, subs, (1.0, 1.0), args.batch, tuple(args.cut), turn_on=on
    )


def run_anchor(args: argparse.Namespace) -> None:
    """
    Two identities on the first block, each against the point's arm-B records: shots
    holding no such loss decode under AO as B, and shots holding one decode as B
    through this module's path with phi left as B has it.
    """
    tab = _table(args)
    path = _blocks(args)[0]
    blk = np.load(path)
    chosen = np.load(ao_root(args) / "select" / path.name)["rows"]
    others = np.setdiff1d(np.arange(len(blk["loc_ptr"]) - 1), chosen)[: args.shots]
    rec = np.load(oracle_arms.arms_root(args) / "arm_B" / path.name)
    dec = _decoder(args)
    ok = True
    for rows, open_phi, what in (
        (others, True, "holding no such loss, under AO"),
        (chosen[: args.shots], False, "holding one, phi as B has it"),
    ):
        got = _decode(dec, [sub_block(blk, rows)], tab, args, open_phi)[0]
        same = np.array_equal(got["pred"], rec["pred"][rows]) and np.array_equal(
            got["tier"], rec["tier"][rows]
        )
        ok &= same
        print(
            f"[anchor] {len(rows)} shots of {path.name} {what}: "
            f"{'as fig3 arm B' if same else 'OTHERWISE than fig3 arm B'}",
            flush=True,
        )
    if not ok:
        raise SystemExit(1)


def _link(src: Path, dst: Path) -> None:
    if not dst.exists() and not dst.is_symlink():
        dst.symlink_to(src.resolve())


def run_decode(args: argparse.Namespace) -> None:
    """
    AO on the selected shots of every block not yet decoded.

    `--group` blocks at a time. Writes the records only; `summary` links the blocks,
    the ML answers and arm B where it runs.
    """
    tab = _table(args)
    base = ao_root(args)
    arms = base / oracle_arms.cascade_of(args)
    out = arms / f"arm_{AO}"
    out.mkdir(parents=True, exist_ok=True)
    b_dir = oracle_arms.arms_root(args) / "arm_B"
    made = {
        **oracle_arms.provenance(args),
        "ao_llr": sorted({float(x) for x in tab["ao_llr"]}),
    }
    rng = f".{args.block_range.replace(':', '-')}" if args.block_range else ""
    (out / f"decode{rng}.json").write_text(
        json.dumps({**vars(args), **made}, indent=1, default=str)
    )
    dec = _decoder(args)
    t0 = time.time()
    todo = [p for p in _blocks(args) if not (out / p.name).exists()]
    for g in range(0, len(todo), args.group):
        paths = todo[g : g + args.group]
        blks = [np.load(p) for p in paths]
        rows = [np.load(base / "select" / p.name)["rows"] for p in paths]
        t1 = time.time()
        got = _decode(
            dec, [sub_block(b, r) for b, r in zip(blks, rows, strict=True)], tab, args
        )
        seconds = (time.time() - t1) / len(paths)
        for path, r, new in zip(paths, rows, got, strict=True):
            b_rec = np.load(b_dir / path.name)
            rec = {k: b_rec[k].copy() for k in ("pred", "tier", "iters")}
            for k in rec:
                rec[k][r] = new[k]
            oracle_arms._save(out / path.name, seconds=np.array(seconds), rows=r, **rec)
            moved = int(
                (
                    (rec["pred"] != b_rec["pred"]).any(axis=1)
                    | (rec["tier"] != b_rec["tier"])
                ).sum()
            )
            print(
                f"[decode {AO}] {path.name}: {len(r)} shots, {moved} differ from B "
                f"({seconds:.0f} s, {time.time() - t0:.0f} s, "
                f"least free {dec.least_free_gb:.1f} GB)",
                flush=True,
            )
    print(f"DECODE {AO} DONE", flush=True)


def run_ml(args: argparse.Namespace) -> None:
    """
    The point's ML answers topped up with the shots AO leaves unaccepted
    (`oracle_arms ml --ml-records`, at its default settings).
    """
    oracle_arms.run_ml(
        argparse.Namespace(
            **vars(args),
            ml_unaccepted=None,
            ml_records=[ao_root(args) / oracle_arms.cascade_of(args) / f"arm_{AO}"],
            ml_read=None,
            ml_width=fallback.WIDTH,
            ml_compile="config",
        )
    )


def run_summary(args: argparse.Namespace) -> None:
    """AO against B on the blocks AO decoded, read whole and under `--read`'s cut."""
    base = ao_root(args)
    arms = base / oracle_arms.cascade_of(args)
    _link(oracle_arms.root(args) / "ml", base / "ml")
    _link(oracle_arms.arms_root(args) / "arm_B", arms / "arm_B")
    for rec in sorted((arms / f"arm_{AO}").glob("block_*.npz")):
        _link(oracle_arms.root(args) / rec.name, base / rec.name)
    reads: list[tuple[str, Any]] = [("summary.json", None)]
    if args.read:
        reads.append(
            (
                f"summary.to_{args.read[-1]}.json",
                decode.accept_labels(args.config, args.read),
            )
        )
    select = score.Selection.of(None, None, args.mix_seeding)
    for name, read in reads:
        run = score.Run.load(
            base, oracle_arms.cascade_of(args), read, select, arms=("B", AO)
        )
        tab = {**score.table(run, "B"), "selection": select.record()}
        (base / oracle_arms.cascade_of(args) / name).write_text(
            json.dumps(tab, indent=1)
        )
        print(f"== {name}")
        print("\n".join(score.lines(tab)))


def run_pool(args: argparse.Namespace) -> None:
    """AO against B over every point of the memory with a summary, pooled."""
    from scripts.prior_mismatch import stats

    cascade = oracle_arms.cascade_of(args)
    found = sorted(
        (per, base / cascade / "summary.json")
        for b, per in points.found(points.ROOT / "always_opposite" / args.tag)
        if b == args.basis
        for base in [points.ROOT / "always_opposite" / args.tag / points.tag(b, per)]
        if (base / cascade / "summary.json").exists()
    )
    if not found:
        raise SystemExit(f"no point of the {args.basis} memory has a summary")
    rows = []
    for per, path in found:
        tab = json.loads(path.read_text())
        if tab["selection"]["blocks"] != "all":
            raise SystemExit(f"{path}: scores a selection of blocks, not all of them")
        row = {"per": per, "shots": tab["shots"], "blocks": tab["block_numbers"]}
        for scoring in score.SCORINGS:
            ao, b = tab["arms"][AO][scoring], tab["arms"]["B"][scoring]
            row[scoring] = {
                "failures": ao["failures"], "reference_failures": b["failures"],
                "only_arm": ao["only_arm"], "only_reference": ao["only_ref"],
            }  # fmt: skip
        rows.append(row)
    pooled = {"shots": sum(r["shots"] for r in rows)}
    for scoring in score.SCORINGS:
        c = {
            k: sum(r[scoring][k] for r in rows)
            for k in ("failures", "reference_failures", "only_arm", "only_reference")
        }
        r = score.ratio_of_counts(
            c["failures"] - c["only_arm"],
            c["only_arm"],
            c["only_reference"],
            pooled["shots"],
        )
        c["p"] = stats.mcnemar(c["only_arm"], c["only_reference"])
        c["ratio"], c["ratio_lo"], c["ratio_hi"] = r if r else (None, None, None)
        pooled[scoring] = c
    out = Path(__file__).resolve().parent / "data" / "always_opposite.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    run = {"tag": args.tag, "basis": args.basis, "cascade": cascade, "reference": "B"}
    table = {"run": run, "points": rows, "pooled": pooled}
    out.write_text(json.dumps(table, indent=1) + "\n")
    for scoring in score.SCORINGS:
        c = pooled[scoring]
        print(
            f"{scoring}: {AO} {c['failures']} against B {c['reference_failures']} in "
            f"{pooled['shots']} shots (only {AO} {c['only_arm']}, only B "
            f"{c['only_reference']}, p {c['p']:.2g}): {c['ratio']:.3f} "
            f"({c['ratio_lo']:.3f} to {c['ratio_hi']:.3f})"
        )
    print(f"wrote {out}")


def run_rules(args: argparse.Namespace) -> None:
    """Where the two rules differ, at every point built, read off its table."""
    rows = []
    for basis, per in points.found(points.ROOT / "always_opposite" / args.tag):
        point = argparse.Namespace(tag=args.tag, basis=basis, per=per)
        tab = np.load(ao_root(point) / "table.npz")
        final = {
            int(m)
            for r in points.experiment(basis, per).readouts
            if r.role == "final"
            for m in r.meas
        }
        wires = [int(m) for m in tab["wire_meas"]]
        rows.append(
            {
                "basis": basis,
                "per": per,
                "readouts_differ": len(wires),
                "final_data_readouts_among_them": sum(m in final for m in wires),
                "final_data_readouts": len(final),
                "locations_differ": len(tab["locs"]),
                "case3_locations": int(tab["loc_case3"].sum()),
            }
        )
        print(
            f"{basis} {200 * per:g}%: the rules differ at {len(wires)} readouts "
            f"({rows[-1]['final_data_readouts_among_them']} of the {len(final)} final"
            f" data readouts), {len(tab['locs'])} locations "
            f"({rows[-1]['case3_locations']} case 3)"
        )
    out = Path(__file__).resolve().parent / "data" / "always_opposite_rules.json"
    out.write_text(json.dumps({"tag": args.tag, "points": rows}, indent=1) + "\n")
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "phase",
        choices=(
            "build",
            "select",
            "anchor",
            "decode",
            "ml",
            "summary",
            "pool",
            "rules",
        ),
    )
    ap.add_argument("--tag", default="fig3")
    ap.add_argument("--basis", default="Z")
    ap.add_argument(
        "--per", type=float, help="the point (every phase but pool and rules)"
    )
    ap.add_argument("--config", default=decode.CONFIG)
    ap.add_argument("--stages", nargs="+", default=["all"])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--group", type=int, default=8, help="decode: blocks a call")
    ap.add_argument(
        "--cut",
        type=int,
        nargs="*",
        default=[],
        help="anchor and decode: the stages at which a "
        "new segment of the cascade starts (decode.decode_blocks)",
    )
    ap.add_argument(
        "--shots", type=int, default=100, help="anchor: shots holding no such loss"
    )
    ap.add_argument(
        "--workers", type=int, default=24, help="build: processes for the map"
    )
    ap.add_argument(
        "--block-range",
        default=None,
        help="A:B, the blocks numbered A to B - 1 (default: all)",
    )
    ap.add_argument(
        "--read",
        nargs="+",
        default=None,
        help="summary: also the cut of the cascade read",
    )
    ap.add_argument(
        "--mix-seeding",
        action="store_true",
        help="summary: score blocks of two seedings together",
    )
    args = ap.parse_args()
    if args.per is None and args.phase not in ("pool", "rules"):
        ap.error(f"{args.phase} needs --per")
    if args.phase in ("anchor", "decode", "ml"):
        import os

        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    {
        "build": run_build,
        "select": run_select,
        "anchor": run_anchor,
        "decode": run_decode,
        "ml": run_ml,
        "summary": run_summary,
        "pool": run_pool,
        "rules": run_rules,
    }[args.phase](args)


if __name__ == "__main__":
    main()
