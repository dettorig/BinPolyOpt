"""
Tests of ob_separation.py (odd beta-cycle inequalities with E^- = {f} on beta-cycles of length 3, that is,
the spanning-tree inequalities with |F| = 2 that are odd beta-cycle inequalities). No file is written.

  1. toy example of the OBSeparator docstring: exactly one cut, with violation 2/3;
  2. exactness against a naive enumeration written from the definition, on small random hypergraphs and
     random points of the standard linearization: for every f, every pair {l1, l2} of other hyperedges and
     every vertex b of l1 & l2, the inequality is kept if active_cuts_families.is_obeta accepts it, and its
     violation is computed from the vertex sets. Per f, the largest violation must equal the one found by
     OBSeparator.separate(), and the sets of f with a violated cut must coincide;
  3. on LP points of two instances of the main test set (SL optimum, RI after 2 rounds, final RI point,
     ST |F| <= 2 after 2 rounds), for every f:
       - separate() and the brute force separate_reference() (no pruning) give the same largest violation;
       - every cut returned by separate() is an odd beta-cycle inequality and not a running-intersection
         one, and its violation recomputed from the vertex sets equals the reported one;
       - the largest violation is at most the largest violation of an ST inequality with |F| <= 2
         (STSeparator), since the family is a subfamily of ST |F| <= 2.

  python verify_ob_separation.py              # about 3 minutes, one Gurobi thread
"""
import itertools
import json
import os
import time
from types import SimpleNamespace

import numpy as np

import random_instances as rg
import st_separation as ss
from active_cuts_families import is_obeta, is_ri
from ob_separation import OBSeparator

HERE = os.path.dirname(os.path.abspath(__file__))
INSTANCES = ["rand40.1250.0", "rand60.1500.0"]   # main test set, regenerated from rand_results/solve
BIG = 10 ** 9
TOL = 1e-5                                       # violation tolerance of the cutting loops
EPS = 1e-9


def per_f_max(cuts):
    """Largest violation per hyperedge f.

    cuts: list of cut dicts with keys "f" (index of f) and "viol" (violation lhs - rhs).
    Example: [{"f": 3, "viol": .2}, {"f": 3, "viol": .5}, {"f": 1, "viol": .1}] -> {3: .5, 1: .1}.
    """
    out = {}
    for c in cuts:
        out[c["f"]] = max(out.get(c["f"], -1.0), c["viol"])
    return out


def set_violation(edges, f, F, reps, zv, ze):
    """Violation of the ST inequality of (f, F, reps) at (zv, ze), computed from the vertex sets.

    edges: list of vertex tuples (vertices 1..n); f: index of f; F: indices of the hyperedges of F;
    reps: representatives; zv: vertex values, zv[0] unused; ze: hyperedge values.
    lhs = sum_{e in F} ze_e - sum_reps zv - ze_f + sum_{U_f} zv,  rhs = |U_f|,  returns lhs - rhs.
    Example: edges [(1,2,3), (1,4), (2,4)], f=0, F=(1,2), reps=(4,), zv=[0,1,1,1,2/3], ze=[0,2/3,2/3]:
             U_f = {3}, lhs = 2/3 + 2/3 - 2/3 - 0 + 1 = 5/3, rhs = 1, violation 2/3.
    """
    U = set(edges[f]).difference(*[set(edges[e]) for e in F])
    lhs = sum(ze[e] for e in F) - sum(zv[v] for v in reps) - ze[f] + sum(zv[v] for v in U)
    return lhs - len(U), tuple(sorted(U))


def naive_per_f(edges, zv, ze):
    """Largest violation per f over the whole family, by enumeration from the definition.

    For every f, every pair {l1, l2} of other hyperedges and every b in l1 & l2, the triple is kept if
    is_obeta(f, [l1, l2], [b]) (beta-cycle of length 3 through f satisfying condition (1)).
    Returns {f: largest violation}, only for the f whose largest violation exceeds TOL.
    Example: on the toy example of set_violation it returns {0: 2/3}.
    """
    E = [frozenset(e) for e in edges]
    best = {}
    for f in range(len(E)):
        for a, c in itertools.combinations([e for e in range(len(E)) if e != f], 2):
            for b in E[a] & E[c]:
                if not is_obeta(E[f], [E[a], E[c]], [b]):
                    continue
                v, _ = set_violation(edges, f, (a, c), (b,), zv, ze)
                if v > TOL:
                    best[f] = max(best.get(f, -1.0), v)
    return best


def random_sl_point(edges, n, rng):
    """A random point of the standard linearization, biased towards violated cuts.

    Vertex values are drawn from {0, 1/3, 1/2, 2/3, 1} or uniformly; each hyperedge value is drawn in
    [max(0, sum_v zv - |e| + 1), min_v zv], so that all SL inequalities hold. Returns (zv, ze) with zv[0] = 0.
    Example: for the edge (1, 2) with zv1 = 1, zv2 = 1/2 the value ze lies in [1/2, 1/2].
    """
    grid = np.array([0, 1 / 3, 1 / 2, 2 / 3, 1])
    zv = np.where(rng.random(n + 1) < 0.6, grid[rng.integers(0, 5, n + 1)], rng.random(n + 1))
    zv[0] = 0.0
    ze = np.empty(len(edges))
    for i, e in enumerate(edges):
        lo = max(0.0, sum(zv[v] for v in e) - len(e) + 1)
        hi = min(zv[v] for v in e)
        ze[i] = hi if rng.random() < 0.5 else lo + rng.random() * (hi - lo)
    return zv, ze


def main():
    # ---- 1. toy example
    toy = SimpleNamespace(n=4, edges=[(1, 2, 3), (1, 4), (2, 4)])
    cuts = OBSeparator(toy).separate(np.array([0, 1, 1, 1, 2 / 3]), np.array([0.0, 2 / 3, 2 / 3]))
    assert len(cuts) == 1 and cuts[0]["F"] == (1, 2) and cuts[0]["reps"] == (4,) and cuts[0]["U"] == (3,)
    assert abs(cuts[0]["viol"] - 2 / 3) < EPS
    print("1. toy example OK:", cuts[0]["F"], cuts[0]["reps"], cuts[0]["U"], round(cuts[0]["viol"], 6))

    # ---- 2. naive enumeration from the definition, small random hypergraphs
    rng = np.random.default_rng(0)
    points = with_cuts = 0
    for n, m, rep in [(8, 14, 0), (8, 20, 1), (10, 20, 2), (10, 30, 3), (12, 30, 4), (12, 40, 5)]:
        inst = rg.generate(n, m, rep, r_max=4, coef_range=100, linear=True, seed=0)
        sep = OBSeparator(inst, tol=TOL)
        for _ in range(40):
            zv, ze = random_sl_point(inst.edges, inst.n, rng)
            fast = per_f_max(sep.separate(zv, ze, max_per_f=BIG))
            naive = naive_per_f(inst.edges, zv, ze)
            assert set(fast) == set(naive), (n, m, rep, set(fast) ^ set(naive))
            assert all(abs(fast[f] - naive[f]) < EPS for f in fast), (n, m, rep)
            points += 1
            with_cuts += bool(naive)
    print(f"2. naive enumeration OK on {points} random SL points ({with_cuts} with a violated cut)")

    # ---- 3. LP points of two instances of the main test set
    for name in INSTANCES:
        d = json.load(open(os.path.join(HERE, "rand_results", "solve", name + ".json")))
        g = d["generator"]
        inst = rg.generate(d["n"], d["m"], g["rep"], r_max=g["r_max"], coef_range=g["coef_range"],
                           linear=g["linear"], seed=g["seed"])
        ob, st = OBSeparator(inst, tol=TOL), ss.STSeparator(inst, tol=TOL)
        E = [frozenset(e) for e in inst.edges]
        for label, fam, rounds in [("SL", "ri", 0), ("RI 2 rounds", "ri", 2), ("RI final", "ri", BIG),
                                   ("ST2 2 rounds", "st", 2)]:
            lp = ss.root_cutting_loop(inst, threads=1, family=fam, max_F=2, max_rounds=rounds,
                                      time_limit=float("inf"), stall_rounds=BIG, return_point=True)
            zv, ze = lp["point"]
            t0 = time.perf_counter()
            fast = ob.separate(zv, ze, max_per_f=BIG)
            t1 = time.perf_counter()
            ref = ob.separate_reference(zv, ze, max_per_f=BIG)
            t2 = time.perf_counter()
            mf, mr = per_f_max(fast), per_f_max(ref)
            ms = per_f_max(st.separate(zv, ze, max_per_f=1, max_F=2))
            assert set(mf) == set(mr), (name, label, set(mf) ^ set(mr))
            assert all(abs(mf[f] - mr[f]) < EPS for f in mf), (name, label)
            for c in fast:
                F, reps = [E[e] for e in c["F"]], list(c["reps"])
                assert len(F) == 2 and is_obeta(E[c["f"]], F, reps) and not is_ri(E[c["f"]], F, reps), c
                v, U = set_violation(inst.edges, c["f"], c["F"], c["reps"], zv, ze)
                assert U == tuple(sorted(c["U"])) and abs(v - c["viol"]) < EPS, c
            assert all(f in ms and mf[f] <= ms[f] + EPS for f in mf), (name, label)
            print(f"3. {name:14s} {label:13s} OK: {len(fast):5d} violated cuts on {len(mf):4d} f, "
                  f"max viol {max(mf.values(), default=0):.4f} (ST |F|<=2: {max(ms.values(), default=0):.4f}); "
                  f"time fast {t1 - t0:5.2f} s, reference {t2 - t1:5.2f} s")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
