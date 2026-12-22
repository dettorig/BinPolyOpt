"""Facet-defining spanning-tree inequalities and gamma-cycles on small random hypergraphs.

Open question of the Conclusion of the article: if a spanning-tree inequality with |F| >= 2
defines a facet of P_G, does the partial hypergraph with hyperedges F + {f} contain a
gamma-cycle through f? For every spanning-tree inequality with |F| <= 4 of every random
hypergraph, this script records whether it defines a facet (rank test on the 2^|V| binary
points, exact) and two gamma-cycle labels (see st_enumeration.gamma_labels):
  contains : some gamma-cycle through f uses hyperedges of F + {f}
  uses_all : some gamma-cycle through f uses all the hyperedges of F + {f}

Random hypergraphs: for every |V| in {5, 6, 7} and |E| in {4, ..., 10}, --per-cell hypergraphs
on the vertex set {1, ..., |V|}. Each hyperedge has a cardinality drawn uniformly from {2, 3, 4}
and vertices drawn uniformly without repetition; a hyperedge identical to one already generated
is drawn again. Some vertices may belong to no hyperedge.

Usage:   python facets_gamma_random.py [--per-cell 20] [--seed 0] [--low-priority]
Output:  facet_results/gamma_random.json (totals and per-hypergraph counts) and
         facet_results/gamma_random_hypergraphs.json (the hypergraphs).
         With the defaults (420 hypergraphs) it runs in about 4 minutes on one core.
"""
import argparse
import json
import os
import random
import time
from collections import Counter

import numpy as np

from st_enumeration import binary_points, enumerate_triples, st_inequality, gamma_labels

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "facet_results")


def random_hypergraph(n, m, rng):
    """Random hypergraph on the vertices 1..n with m distinct hyperedges (sampling above).

    Hyperedges are named by their sorted vertices, e.g. {2, 5, 7} -> "e257".
    Example: random_hypergraph(5, 4, random.Random(0)) -> (V = [1..5], E with 4 hyperedges).
      n : number of vertices, m : number of hyperedges, rng : a random.Random instance
    """
    E = {}
    while len(E) < m:
        c = rng.choice([2, 3, 4])
        if c > n:
            continue
        S = sorted(rng.sample(range(1, n + 1), c))
        E.setdefault("e" + "".join(map(str, S)), set(S))
    return list(range(1, n + 1)), E


def analyse(V, E, max_F=4):
    """Facet and gamma labels of every distinct spanning-tree inequality with |F| <= max_F.

    The inequality fixes f (the only hyperedge with coefficient -1) and F (those with +1), and
    the gamma labels depend on (f, F) only, so each distinct inequality gets one label.
    Example: Example 1 of the article with max_F = 5 -> 138 inequalities, 18 facets.
      returns : list of dicts {"F_size", "facet", "contains", "uses_all"}
    """
    P = binary_points(V, E)
    labels, seen = {}, {}
    for f, F, T, reps in enumerate_triples(V, E, max_F):
        key = (f, F)
        if key not in labels:
            labels[key] = gamma_labels(f, F, E) if len(F) >= 2 else (False, False)
        vec = st_inequality(V, E, f, F, reps)
        seen.setdefault(vec, (len(F), labels[key]))
    if not seen:                                   # no spanning-tree inequality at all
        return []
    vecs = list(seen)
    A = np.array([v[:-1] for v in vecs], dtype=int)
    b = np.array([v[-1] for v in vecs], dtype=int)
    LHS = P @ A.T                                  # points x inequalities
    if not (LHS <= b).all():
        raise RuntimeError("a spanning-tree inequality is not valid")
    ones = np.ones((P.shape[0], 1), dtype=int)
    rows = []
    for j, v in enumerate(vecs):
        tight = LHS[:, j] == b[j]
        facet = bool(tight.sum() >= P.shape[1] and np.linalg.matrix_rank(
            np.hstack([P[tight], ones[tight]])) == P.shape[1])
        k, (contains, uses_all) = seen[v]
        rows.append({"F_size": k, "facet": facet, "contains": contains, "uses_all": uses_all})
    return rows


def summarize(rows):
    """Counts over a list of labelled inequalities (dict keys of |F| are strings, for JSON).

    Example key: "facets_without_gamma_contains_by_F" = {"1": 3439} means 3439 facet-defining
    inequalities without a gamma-cycle through f (reading 'contains'), all with |F| = 1.
    """
    def by_F(it):
        return {str(k): v for k, v in sorted(Counter(r["F_size"] for r in it).items())}
    s = {"inequalities": len(rows), "facets": sum(r["facet"] for r in rows),
         "inequalities_by_F": by_F(rows), "facets_by_F": by_F(r for r in rows if r["facet"])}
    for lab in ("contains", "uses_all"):
        s[f"facets_without_gamma_{lab}_by_F"] = by_F(r for r in rows if r["facet"] and not r[lab])
        s[f"Fge2_without_gamma_{lab}"] = sum(r["F_size"] >= 2 and not r[lab] for r in rows)
        s[f"Fge2_without_gamma_{lab}_facets"] = sum(r["F_size"] >= 2 and not r[lab] and r["facet"]
                                                    for r in rows)
    return s


def add_into(total, s):
    """Add the counts of summary s into total (integers and dicts of counts), in place.

    Example: total = {"facets": 5, "facets_by_F": {"1": 2}}, s = {"facets": 3,
    "facets_by_F": {"1": 1, "2": 4}} -> total = {"facets": 8, "facets_by_F": {"1": 3, "2": 4}}.
    """
    for k, v in s.items():
        if isinstance(v, dict):
            d = total.setdefault(k, {})
            for kk, vv in v.items():
                d[kk] = d.get(kk, 0) + vv
        else:
            total[k] = total.get(k, 0) + v


def set_low_priority():
    """Lower this process to the Windows 'idle' priority class; does nothing elsewhere."""
    try:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x40)
    except (AttributeError, OSError):
        pass


def main():
    """Generate the hypergraphs, analyse them, print and save the totals (see module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--per-cell", type=int, default=20, help="hypergraphs per (|V|, |E|)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--low-priority", action="store_true")
    args = ap.parse_args()
    if args.low_priority:
        set_low_priority()

    rng = random.Random(args.seed)
    hypergraphs, per, total = [], [], {}
    t0 = time.time()
    for n in (5, 6, 7):
        for m in range(4, 11):
            for rep in range(args.per_cell):
                V, E = random_hypergraph(n, m, rng)
                t = time.time()
                s = summarize(analyse(V, E))
                add_into(total, s)
                hypergraphs.append({"n": n, "m": m, "rep": rep,
                                    "E": {k: sorted(v) for k, v in E.items()}})
                per.append({"n": n, "m": m, "rep": rep, "time": round(time.time() - t, 3), **s})
                print(f"  |V|={n} |E|={m:2d} rep={rep:2d}: {s['inequalities']:6d} inequalities, "
                      f"{s['facets']:4d} facets", flush=True)
    total.update({"hypergraphs": len(hypergraphs), "per_cell": args.per_cell, "seed": args.seed,
                  "time_total": round(time.time() - t0, 1)})

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "gamma_random_hypergraphs.json"), "w") as fh:
        json.dump(hypergraphs, fh, indent=1)
    with open(os.path.join(OUT_DIR, "gamma_random.json"), "w") as fh:
        json.dump({"total": total, "per_hypergraph": per}, fh, indent=1)
    print("\nTOTAL")
    for k, v in total.items():
        print(f"  {k:40s} {v}")


if __name__ == "__main__":
    main()
