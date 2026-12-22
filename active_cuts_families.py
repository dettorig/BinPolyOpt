"""
Active spanning-tree cuts by family (article, Section 6.3): among the spanning-tree inequalities with a
nonzero dual multiplier in the final LP of the cutting-plane loop (the cuts passed to Gurobi as user
cuts), count how many have |F| = 1, 2, 3, and how many of them are also running-intersection
inequalities (Proposition 3) or odd beta-cycle inequalities (Proposition 2).

An ST inequality has a single hyperedge with coefficient -1, namely f. Hence it is
  - a running-intersection (RI) inequality iff it is one with center f and neighbors F, with exactly one
    empty set N (Proposition 3): every e in F meets f and the representatives are the vertices u_i of a
    running intersection ordering of the traces e & f; in particular all representatives lie in f;
  - an odd beta-cycle (OB) inequality iff it is one with E^- = {f} and E^+ = F (Proposition 2): every
    vertex lies in at most two hyperedges of F + {f} (condition (1)), and F can be ordered e_2, ..., e_m
    so that f, e_2, ..., e_m is a cycle whose vertices v_3, ..., v_m are the representatives; by
    condition (1) no representative lies in f.
So the two families never overlap. Cuts with |F| = 1 are 2-link (flower and RI) inequalities.

The cuts are read from rand_results/solve/*.json (runs.<ST2|ST3>.cuts, edge indices); the hypergraphs
are regenerated from the generator settings stored in each file. Nothing is written.

  python active_cuts_families.py            # about one minute
"""
import glob
import json
from collections import Counter
from itertools import permutations

import random_instances as rg

DATA = "rand_results/solve/rand*.json"
RUNS = ("ST2", "ST3")


def assign(reps, sets):
    """True if the multiset reps can be matched one-to-one to sets, each rep lying in its set.

    reps: list of vertices (may repeat); sets: list of sets, same length as reps.
    Example: assign([6, 6], [{6, 1}, {6}]) -> True; assign([1, 6], [{6}, {6}]) -> False.
    """
    return any(all(r in S for r, S in zip(p, sets)) for p in set(permutations(reps)))


def is_ri(f, F, reps):
    """True if the ST inequality of (f, F, reps) is a running-intersection inequality.

    f: frozenset (the hyperedge with coefficient -1); F: list of frozensets; reps: list of |F|-1 vertices.
    Tries every ordering of the traces e & f: N of the first is empty, N of each later one must be
    nonempty and contained in an earlier trace, and the reps must be a choice of one vertex u_i per N.
    Example: f={1,2,3}, F=[{1,4},{1,2,5}], reps=[1] -> True (traces {1}, {1,2}; N({1,2}) = {1});
             f={1,2,3}, F=[{1,4},{2,4}], reps=[4] -> False (4 is not in f).
    """
    if any(not (e & f) for e in F):
        return False
    T = [e & f for e in F]
    for order in permutations(range(len(F))):
        seen, Ns, ok = set(T[order[0]]), [], True
        for pos in range(1, len(order)):
            N = T[order[pos]] & seen
            if not N or not any(N <= T[order[j]] for j in range(pos)):
                ok = False
                break
            Ns.append(N)
            seen |= T[order[pos]]
        if ok and assign(reps, Ns):
            return True
    return False


def is_obeta(f, F, reps):
    """True if the ST inequality of (f, F, reps) is an odd beta-cycle inequality (E^- = {f}).

    Needs |F| >= 2, condition (1) (every vertex in at most two hyperedges of F + {f}) and an ordering
    e_2, ..., e_m of F with f & e_2, f & e_m nonempty and reps = one vertex of each e_i & e_{i+1}.
    Example: f={1,2,3}, F=[{1,4},{2,4}], reps=[4] -> True (beta-cycle 1, f, 2, {2,4}, 4, {1,4}, 1);
             f={1,2,3}, F=[{1,4},{1,2,4}], reps=[4] -> False (vertex 1 lies in three hyperedges).
    """
    if len(F) < 2:
        return False
    if max(Counter(v for e in F + [f] for v in e).values()) > 2:
        return False
    for order in permutations(F):
        if not (order[0] & f) or not (order[-1] & f):
            continue
        inter = [order[i] & order[i + 1] for i in range(len(order) - 1)]
        if all(inter) and assign(reps, inter):
            return True
    return False


def classify(path=DATA, runs=RUNS):
    """Count the active ST cuts of each run by (|F|, family), family in {"RI", "OB", "new"}.

    Returns {run: Counter}, summed over all instances matching path. Also checks that every stored cut
    is consistent with the regenerated hypergraph (U = f minus the union of F, |C_f| >= 2, |F|-1 reps).
    Example: classify()["ST2"][(2, "OB")] -> 30427 on the 50 instances of the article.
    """
    counts = {r: Counter() for r in runs}
    for fn in sorted(glob.glob(path)):
        d = json.load(open(fn))
        g = d["generator"]
        inst = rg.generate(d["n"], d["m"], g["rep"], r_max=g["r_max"], coef_range=g["coef_range"],
                           linear=g["linear"], seed=g["seed"])
        E = [frozenset(e) for e in inst.edges]
        for r in runs:
            for c in d["runs"][r]["cuts"]:
                f, F = E[c["f"]], [E[i] for i in c["F"]]
                cov = frozenset().union(*F)
                assert set(c["U"]) == f - cov and len(f & cov) >= 2 and len(c["reps"]) == len(F) - 1, fn
                ri, ob = is_ri(f, F, c["reps"]), is_obeta(f, F, c["reps"])
                assert not (ri and ob)
                counts[r][(len(F), "RI" if ri else "OB" if ob else "new")] += 1
    return counts


if __name__ == "__main__":
    n_inst = len(glob.glob(DATA))
    for r, cnt in classify().items():
        total = sum(cnt.values())
        print(f"{r}: {total:,} active ST cuts over {n_inst} instances ({total / n_inst:.0f} per instance)")
        for k in sorted({k for k, _ in cnt}):
            row = {fam: cnt[(k, fam)] for fam in ("RI", "OB", "new")}
            tk = sum(row.values())
            parts = "  ".join(f"{fam} {v:6,} ({100 * v / tk:4.1f}%)" for fam, v in row.items())
            print(f"  |F|={k}: {tk:6,}   {parts}")
