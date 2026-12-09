"""
Checks for the |F| <= 3 spanning-tree family (st_separation.py, max_F=3).

Family F_3: spanning-tree inequalities (thesis, Theorem 2) with |F| <= 3: f in E, F ⊆ E \\ {f},
I(F) connected, H = {f} ∪ F with a Berge-cycle through f, T any spanning tree of I(F), any
representatives. Everything here is written from these definitions, independently of the fast
separator (explicit Berge-cycle search, literal enumeration of trees and representatives).

  lemma   : with I(F) connected, Berge-cycle through f  <=>  |C_f| >= 2   (random hypergraphs)
  check 1 : every cut generated in every round is valid at all 0/1 points
  check 2 : fast separator vs literal reference: same maximum violation for every f, on the LP
            points of every round (bern instances and random hypergraphs)
  check 3 : tiny hypergraphs: LP with the whole family up front = LP of the cutting loop
  check 4 : PORTA facets of the thesis examples that are spanning-tree inequalities:
            which ones belong to F_3 (and how many need |F| >= 4)

  python verify_family3.py [lemma] [check1] [check2] [check3] [check4]
"""
import itertools as it
import random
import sys
import time

import numpy as np
import gurobipy as gp
from gurobipy import GRB

import bern_instances as bi
import st_separation as ss

TOL = 1e-5


# ----------------------------------------------------------------------------- instances

def instance_from_edges(name, n, edges, seed=0):
    """Instance with the given edges and random integer costs (for LP / separation tests)."""
    rng = random.Random(seed)
    edges = [tuple(sorted(e)) for e in edges]
    cost = [float(rng.choice([-1, 1]) * rng.randint(1, 20)) for _ in edges]
    lin = {v: float(rng.randint(-10, 10)) for v in range(1, n + 1)}
    return bi.Instance(name=name, n=n, edges=edges, cost=cost, lin=lin, const=0.0)


def random_hypergraph(seed, n=8, m=8, sizes=(2, 3, 4)):
    rng = random.Random(seed)
    edges = set()
    while len(edges) < m:
        k = rng.choice(sizes)
        edges.add(tuple(sorted(rng.sample(range(1, n + 1), k))))
    return instance_from_edges(f"rand{seed}", n, sorted(edges), seed)


def thesis_instance(path, seed=0):
    rows = np.loadtxt(path, dtype=int)
    n = rows.shape[1]
    edges = [tuple(int(j) + 1 for j in np.flatnonzero(r)) for r in rows]
    return instance_from_edges(path, n, edges, seed)


# ----------------------------------------------------------------------------- definitions

def connected(S, F):
    F = list(F)
    seen, todo = {F[0]}, [F[0]]
    while todo:
        a = todo.pop()
        for b in F:
            if b not in seen and S[a] & S[b]:
                seen.add(b)
                todo.append(b)
    return len(seen) == len(F)


def explicit_berge_through_f(S, f, F):
    """Berge-cycle v1, f, v2, g1, v3, ..., gt, v1 with g's an ordered subset of F, distinct vertices."""
    for t in range(1, len(F) + 1):
        for seq in it.permutations(F, t):
            # vertex slots: v1 in f∩g_t, v2 in f∩g_1, then g_i ∩ g_{i+1}
            slots = [S[f] & S[seq[-1]], S[f] & S[seq[0]]] + [S[seq[i]] & S[seq[i + 1]] for i in range(t - 1)]
            if any(not s for s in slots):
                continue
            for pick in it.product(*slots):
                if len(set(pick)) == len(pick):
                    return True
    return False


def spanning_trees_with_reps(S, F):
    """All (tree, reps multiset) for |F| <= 3: list of sorted rep tuples, one per tree x representatives."""
    F = list(F)
    out = set()
    if len(F) == 1:
        out.add(())
    elif len(F) == 2:
        for b in S[F[0]] & S[F[1]]:
            out.add((b,))
    else:
        for m in F:                               # every spanning tree on 3 nodes is a path with middle m
            l1, l2 = [e for e in F if e != m]
            for b in S[l1] & S[m]:
                for c in S[l2] & S[m]:
                    out.add(tuple(sorted((b, c))))
    return out


def enumerate_family(inst, max_F=3):
    """All inequalities of F_{max_F} as (f, F tuple, reps tuple); only for tiny hypergraphs."""
    S = [set(e) for e in inst.edges]
    E = range(inst.m)
    out = []
    for f in E:
        others = [e for e in E if e != f]
        for size in range(1, max_F + 1):
            for F in it.combinations(others, size):
                if not connected(S, F) or not explicit_berge_through_f(S, f, F):
                    continue
                for reps in spanning_trees_with_reps(S, F):
                    out.append((f, F, reps))
    return out


def in_family(inst, cut, max_F=3):
    S = [set(e) for e in inst.edges]
    f, F, reps, U = cut["f"], tuple(sorted(cut["F"])), tuple(sorted(cut["reps"])), set(cut["U"])
    if f in F or len(set(F)) != len(F) or not 1 <= len(F) <= max_F:
        return False
    if U != S[f] - set().union(*(S[e] for e in F)):
        return False
    return (connected(S, F) and explicit_berge_through_f(S, f, F)
            and reps in spanning_trees_with_reps(S, F))


def violation(inst, z, f, F, reps):
    """z: dict with ('v', i) and ('e', j) values."""
    S = inst.edges
    U = set(S[f]) - set().union(*(set(S[e]) for e in F))
    return (sum(z[("e", e)] for e in F) - sum(z[("v", v)] for v in reps) - z[("e", f)]
            + sum(z[("v", v)] for v in U) - len(U))


# ----------------------------------------------------------------------------- reference separator

def reference_max_violation(inst, zv, ze, max_F=3):
    """
    Literal maximum violation per f over F_{max_F} (no pruning, no classes, no top-k tables):
    all F (as middle + leaves for |F| = 3), all representatives; the Berge condition is checked
    with the explicit search on candidates in decreasing order of violation.
    Returns {f: max violation} for f with a positive maximum.
    """
    S = [set(e) for e in inst.edges]
    M = np.array([sum(1 << (v - 1) for v in e) for e in inst.edges], dtype=np.int64)
    m = inst.m
    zvec = np.asarray(zv, dtype=float)
    best = {}

    def pen(f, cover_mask):
        return sum(1.0 - zvec[v] for v in inst.edges[f] if not (cover_mask >> (v - 1)) & 1)

    for f in range(m):
        cands = []                                     # (violation, F tuple)
        others = [e for e in range(m) if e != f]
        for e in others:                               # |F| = 1
            cands.append((ze[e] - ze[f] - pen(f, M[e]), (e,)))
        for e1, e2 in it.combinations(others, 2):      # |F| = 2
            for b in S[e1] & S[e2]:
                cands.append((ze[e1] + ze[e2] - zvec[b] - ze[f] - pen(f, M[e1] | M[e2]), (e1, e2)))
        if max_F >= 3:                                 # |F| = 3: middle m, leaves l1, l2
            for mid in others:
                L = np.array([e for e in others if e != mid and S[e] & S[mid]], dtype=np.int64)
                if L.size < 2:
                    continue
                i1, i2 = np.triu_indices(L.size, 1)
                l1, l2 = L[i1], L[i2]
                pens = np.array([pen(f, int(M[mid] | M[a] | M[b])) for a, b in zip(l1, l2)])
                base = ze[mid] + ze[l1] + ze[l2] - ze[f] - pens
                for b in S[mid]:
                    for c in S[mid]:
                        okk = (((M[l1] >> (b - 1)) & 1) == 1) & (((M[l2] >> (c - 1)) & 1) == 1)
                        okk |= (((M[l2] >> (b - 1)) & 1) == 1) & (((M[l1] >> (c - 1)) & 1) == 1)
                        if not okk.any():
                            continue
                        v = base[okk] - zvec[b] - zvec[c]
                        for val, a, bb in zip(v, l1[okk], l2[okk]):
                            if val > TOL:
                                cands.append((float(val), tuple(sorted((mid, int(a), int(bb))))))
        cands.sort(key=lambda t: -t[0])
        for val, F in cands:
            if val <= TOL:
                break
            if connected(S, F) and explicit_berge_through_f(S, f, F):
                best[f] = val
                break
    return best


def fast_max_violation(sep, zv, ze, max_F=3):
    out = {}
    for c in sep.separate(zv, ze, max_per_f=1, max_F=max_F):
        out[c["f"]] = max(out.get(c["f"], -1), c["viol"])
    return out


# ----------------------------------------------------------------------------- checks

def check_lemma(n_graphs=300):
    print("\n[lemma] Berge-cycle through f  <=>  |C_f| >= 2   (I(F) connected, |F| <= 3)")
    tested = 0
    for seed in range(n_graphs):
        inst = random_hypergraph(seed, n=random.Random(seed).randint(5, 9), m=7)
        S = [set(e) for e in inst.edges]
        for f in range(inst.m):
            others = [e for e in range(inst.m) if e != f]
            for size in (1, 2, 3):
                for F in it.combinations(others, size):
                    if not connected(S, F):
                        continue
                    Cf = S[f] & set().union(*(S[e] for e in F))
                    assert explicit_berge_through_f(S, f, F) == (len(Cf) >= 2), (inst.edges, f, F)
                    tested += 1
    print(f"  OK on {tested:,} (f, F) pairs from {n_graphs} random hypergraphs")


def lp_rounds(inst, max_F=3, rounds=30):
    """Yields the LP point of every round of a simple cutting loop (fast separator, max_per_f=3)."""
    model, zv, ze = ss.build_standard_linearization(inst, binary=False, threads=6)
    sep = ss.STSeparator(inst, tol=TOL)
    model.optimize()
    for _ in range(rounds):
        zvv = np.zeros(inst.n + 1)
        for v, var in zv.items():
            zvv[v] = var.X
        zev = np.array(model.getAttr("X", ze))
        yield zvv, zev, sep
        cuts = sep.separate(zvv, zev, max_F=max_F)[:300]
        if not cuts:
            break
        for c in cuts:
            lhs, rhs = ss.cut_expression(c, zv, ze)
            model.addConstr(lhs <= rhs)
        model.optimize()
    model.dispose()


def check1():
    print("\n[check 1] validity of every generated cut at all 0/1 points")
    insts = [bi.load_instance(20, r) for r in (5, 10, 15)]
    insts += [thesis_instance(p, s) for p in ("epsilon_reduced.incidence.txt", "epsilon_full.incidence.txt",
                                              "delta_extended.incidence.txt") for s in range(3)]
    for inst in insts:
        loop = ss.root_cutting_loop(inst, threads=6, max_F=3, time_limit=1e9, max_rounds=10**6,
                                    stall_rounds=10**9, return_all_cuts=True)
        cuts = loop["all_cuts"]
        n3 = sum(len(c["F"]) == 3 for c in cuts)
        t = time.perf_counter()
        bad, tight = ss.verify_cuts_bruteforce(inst, cuts) if cuts else (0, 0)
        outside = sum(not in_family(inst, c) for c in cuts)
        print(f"  {inst.name:32s} cuts={len(cuts):5d} (|F|=3: {n3:4d})  invalid={bad}  tight={tight}  "
              f"not in family={outside}  ({time.perf_counter() - t:.1f}s)", flush=True)
        assert bad == 0 and outside == 0


def check2():
    print("\n[check 2] fast vs literal reference separator: max violation per f, every round")
    cases = [random_hypergraph(s, n=9, m=12) for s in range(40)]
    cases += [thesis_instance(p, s) for p in ("epsilon_reduced.incidence.txt", "epsilon_full.incidence.txt",
                                              "delta_extended.incidence.txt") for s in range(5)]
    cases += [bi.load_instance(30, 4), bi.load_instance(35, 4), bi.load_instance(20, 5)]
    total_pts = 0
    for inst in cases:
        pts = 0
        t = time.perf_counter()
        for zvv, zev, sep in lp_rounds(inst):
            fast = fast_max_violation(sep, zvv, zev)
            ref = reference_max_violation(inst, zvv, zev)
            keys = set(fast) | set(ref)
            diff = max([abs(fast.get(k, 0.0) - ref.get(k, 0.0)) for k in keys] or [0.0])
            if diff > 1e-6 or set(fast) != set(ref):
                print(f"  MISMATCH on {inst.name}: fast={len(fast)} ref={len(ref)} max diff={diff:.2e}")
                worst = sorted(keys, key=lambda k: -abs(fast.get(k, 0) - ref.get(k, 0)))[:5]
                for k in worst:
                    print(f"     f={k} {inst.edges[k]}: fast={fast.get(k)} ref={ref.get(k)}")
                raise SystemExit(1)
            pts += 1
        total_pts += pts
        if inst.name.startswith("bern") or inst.name.endswith(".txt"):
            print(f"  {inst.name:32s} {pts} LP points agree  ({time.perf_counter() - t:.1f}s)", flush=True)
    print(f"  OK: {total_pts} LP points on {len(cases)} hypergraphs, identical maxima for every f")


def check2b():
    """
    check 2 on LP points where |F| = 3 matters: objectives = left-hand sides of the PORTA |F| = 3
    facets (thesis examples), plus random hypergraphs; counts points where the maximum violation of
    some f is attained only with |F| = 3 (i.e. strictly larger than the |F| <= 2 maximum).
    """
    import inequality_classifier as ic
    print("\n[check 2b] fast vs reference on LP points where |F| = 3 is decisive")
    cases = []
    for ieq, inc in (("MPG8,6.poi.ieq", "MPG8,6.im"), ("MPG9,7.poi.ieq", "MPG9,7.im")):
        base = thesis_instance(inc)
        n, m = base.n, base.m
        for _, line, coeffs, rhs, label in ic.classify_poi_ieq_file(ieq, range(1, n + 1), range(n + 1, n + m + 1),
                                                                    output_txt="nul"):
            if label.startswith("nonstandard"):
                cases.append(bi.Instance(name=f"{inc}:{line[:6]}", n=n, edges=base.edges,
                                         cost=[-float(coeffs.get(n + 1 + e, 0)) for e in range(m)],
                                         lin={v: -float(c) for v, c in coeffs.items() if v <= n}, const=0.0))
    cases += [random_hypergraph(1000 + s, n=10, m=14) for s in range(60)]
    pts = decisive = 0
    for inst in cases:
        for zvv, zev, sep in lp_rounds(inst):
            fast = fast_max_violation(sep, zvv, zev)
            ref = reference_max_violation(inst, zvv, zev)
            keys = set(fast) | set(ref)
            diff = max([abs(fast.get(k, 0.0) - ref.get(k, 0.0)) for k in keys] or [0.0])
            if diff > 1e-6 or set(fast) != set(ref):
                print(f"  MISMATCH on {inst.name}: max diff={diff:.2e}")
                raise SystemExit(1)
            ref2 = reference_max_violation(inst, zvv, zev, max_F=2)
            decisive += sum(1 for k in ref if ref[k] > ref2.get(k, 0.0) + 1e-6)
            pts += 1
    print(f"  OK: {pts} LP points on {len(cases)} cases agree; "
          f"(point, f) pairs where |F| = 3 is strictly more violated than |F| <= 2: {decisive}")


def check3():
    print("\n[check 3] tiny hypergraphs: LP(SL + whole family up front) vs cutting loop")
    cases = [thesis_instance(p, s) for p in ("epsilon_reduced.incidence.txt", "epsilon_full.incidence.txt",
                                             "delta_original.incidence.txt", "delta_extended.incidence.txt")
             for s in range(5)]
    cases += [random_hypergraph(s, n=9, m=10) for s in range(20)]
    n_diff23 = 0
    for inst in cases:
        res = {}
        for max_F in (2, 3):
            fam = enumerate_family(inst, max_F)
            model, zv, ze = ss.build_standard_linearization(inst, binary=False, threads=6)
            for f, F, reps in fam:
                U = set(inst.edges[f]) - set().union(*(set(inst.edges[e]) for e in F))
                lhs = gp.quicksum(ze[e] for e in F) - gp.quicksum(zv[v] for v in reps) - ze[f] \
                    + gp.quicksum(zv[v] for v in U)
                model.addConstr(lhs <= len(U))
            model.optimize()
            full = model.ObjVal
            model.dispose()
            loop = ss.root_cutting_loop(inst, threads=6, max_F=max_F, time_limit=1e9, max_rounds=10**6,
                                        stall_rounds=10**9)
            assert loop["stop_reason"] == "no_violated_cut"
            assert abs(full - loop["lp_st"]) <= 1e-6 * max(1, abs(full)), (inst.name, max_F, full, loop["lp_st"])
            res[max_F] = (len(fam), full)
        n_diff23 += res[3][1] > res[2][1] + 1e-6
    print(f"  OK: whole-family LP = loop LP on {len(cases)} hypergraphs for |F|<=2 and |F|<=3")
    print(f"  |F|<=3 bound strictly better than |F|<=2 on {n_diff23} of {len(cases)} (instance, objective) pairs")


def check4():
    import inequality_classifier as ic
    print("\n[check 4] PORTA facets of the thesis examples that are spanning-tree inequalities")
    for ieq, inc in (("MPG8,6.poi.ieq", "MPG8,6.im"), ("MPG9,7.poi.ieq", "MPG9,7.im")):
        inst = thesis_instance(inc)
        n, m = inst.n, inst.m
        rows = ic.classify_poi_ieq_file(ieq, range(1, n + 1), range(n + 1, n + m + 1), output_txt="nul")
        by_size, in_fam, outside = {}, 0, 0
        for _, line, coeffs, rhs, label in rows:
            if not label.startswith("nonstandard"):
                continue
            ecoef = {j - n - 1: c for j, c in coeffs.items() if j > n}
            vcoef = {j: c for j, c in coeffs.items() if j <= n}
            fs = [e for e, c in ecoef.items() if c == -1]
            F = tuple(sorted(e for e, c in ecoef.items() if c == 1))
            if len(fs) != 1 or len(fs) + len(F) != len(ecoef) or not F:
                continue                                # not spanning-tree shaped
            f = fs[0]
            reps = tuple(sorted(v for v, c in vcoef.items() for _ in range(-c) if c < 0))
            U = tuple(sorted(v for v, c in vcoef.items() if c == 1))
            if any(c not in (-2, -1, 1) for c in vcoef.values()) or rhs != len(U):
                continue
            cut = dict(f=f, F=F, reps=reps, U=U)
            if len(F) <= 3:
                ok = in_family(inst, cut)
                in_fam += ok
                outside += not ok
            by_size[len(F)] = by_size.get(len(F), 0) + 1
        print(f"  {ieq}: spanning-tree-shaped facets by |F|: {dict(sorted(by_size.items()))}; "
              f"with |F|<=3: {in_fam} in F_3, {outside} not (shape only)")


def check5():
    """
    For every PORTA facet with |F| = 3 (thesis examples): maximise its left-hand side over the LP with
    the |F| <= 2 family and with the |F| <= 3 family (cutting loop, exact). A facet cannot be implied by
    valid inequalities that are not multiples of it, so the |F| <= 2 LP must exceed the right-hand
    side, while the |F| <= 3 LP (which contains the facet) must reach exactly the right-hand side.
    """
    import inequality_classifier as ic
    print("\n[check 5] |F| = 3 facets used as objectives: max over LP(|F|<=2) vs LP(|F|<=3)")
    for ieq, inc in (("MPG8,6.poi.ieq", "MPG8,6.im"), ("MPG9,7.poi.ieq", "MPG9,7.im")):
        base = thesis_instance(inc)
        n, m = base.n, base.m
        rows = ic.classify_poi_ieq_file(ieq, range(1, n + 1), range(n + 1, n + m + 1), output_txt="nul")
        for _, line, coeffs, rhs, label in rows:
            ecoef = {j - n - 1: c for j, c in coeffs.items() if j > n}
            if not label.startswith("nonstandard") or sorted(ecoef.values()).count(1) != 3 \
                    or list(ecoef.values()).count(-1) != 1 or len(ecoef) != 4:
                continue
            # minimise -a.z  (i.e. maximise a.z)
            inst = bi.Instance(name="facet", n=n, edges=base.edges,
                               cost=[-float(ecoef.get(e, 0)) for e in range(m)],
                               lin={v: -float(c) for v, c in coeffs.items() if v <= n}, const=0.0)
            val = {}
            for max_F in (2, 3):
                loop = ss.root_cutting_loop(inst, threads=6, max_F=max_F, time_limit=1e9, max_rounds=10**6,
                                            stall_rounds=10**9)
                val[max_F] = -loop["lp_st"]
            ok = val[2] > rhs + 1e-6 and abs(val[3] - rhs) <= 1e-6
            print(f"  {ieq} {line.split(')', 1)[1].strip():60s} rhs={rhs}  max|F|<=2: {val[2]:.4f}  "
                  f"max|F|<=3: {val[3]:.4f}  {'OK' if ok else 'UNEXPECTED'}", flush=True)


if __name__ == "__main__":
    todo = sys.argv[1:] or ["lemma", "check1", "check2", "check3", "check4", "check5"]
    for name in todo:
        {"lemma": check_lemma, "check1": check1, "check2": check2, "check2b": check2b, "check3": check3, "check4": check4,
         "check5": check5}[name]()
