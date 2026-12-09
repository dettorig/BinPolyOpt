"""
Verification that the cutting-plane loop computes the same LP bound as adding the whole
spanning-tree family up front.

Family F_2: all spanning-tree inequalities (thesis, Theorem 2) with |F| <= 2, i.e.
  |F| = 1: F = {e},       |f ∩ e| >= 2                       (H has a 2-cycle through f)
  |F| = 2: F = {e1, e2},  e1 ∩ e2 != ∅ (I(F) connected), H = {f, e1, e2} has a Berge-cycle
           through f, and every representative b in e1 ∩ e2.
The family is enumerated here directly from these definitions, independently of the separator
in st_separation.py (no class/top-two argument, no restriction to edges meeting f).

For each instance:
  1. cutting loop with all caps off  -> LP_loop, final point z*  (must stop with no violated cut)
  2. max violation of z* over the whole enumerated family          (must be <= tolerance)
  3. LP over SL + whole family (DPDG-style, all up front)           -> LP_full
  4. LP over SL + only the cuts kept by the loop (nonzero duals)    -> LP_kept
  Expected: LP_loop = LP_full = LP_kept.

  python verify_cutting_plane.py 20.5 30.4 35.4 25.6
"""
import sys
import time

import numpy as np
import scipy.sparse as sp
import gurobipy as gp
from gurobipy import GRB

import bern_instances as bi
import st_separation as ss


def popcount(x):
    x = x.astype(np.uint64)
    c = np.zeros(x.shape, dtype=np.int64)
    while np.any(x):
        c += (x & np.uint64(1)).astype(np.int64)
        x = x >> np.uint64(1)
    return c


def enumerate_family(inst):
    """Arrays (f, e1, e2, b, Umask): e2 = b = -1 for |F| = 1. Umask = f \\ (union of F) as bitmask."""
    m = inst.m
    M = np.array([sum(1 << (v - 1) for v in e) for e in inst.edges], dtype=np.uint64)
    out_f, out_e1, out_e2, out_b, out_U = [], [], [], [], []
    for f in range(m):
        Mf = M[f]
        others = np.array([e for e in range(m) if e != f], dtype=np.int64)
        # |F| = 1
        two = popcount(M[others] & Mf) >= 2
        e = others[two]
        out_f.append(np.full(e.size, f)); out_e1.append(e); out_e2.append(np.full(e.size, -1))
        out_b.append(np.full(e.size, -1)); out_U.append(Mf & ~M[e])
        # |F| = 2
        i1, i2 = np.triu_indices(others.size, 1)
        e1, e2 = others[i1], others[i2]
        B = M[e1] & M[e2]
        keep = B != 0                                           # I(F) connected
        e1, e2, B = e1[keep], e2[keep], B[keep]
        A, C = Mf & M[e1], M[e2] & Mf
        pa, pc = popcount(A), popcount(C)
        two_cycle = (pa >= 2) | (pc >= 2)
        # 3-cycle f -> e1 -> e2 -> f with distinct a in A, b in B, c in C
        # (only needed when |A| <= 1 and |C| <= 1: then a, c are forced)
        tri = (pa == 1) & (pc == 1) & (A != C) & ((B & ~(A | C)) != 0)
        berge = two_cycle | tri
        e1, e2, B = e1[berge], e2[berge], B[berge]
        U = Mf & ~(M[e1] | M[e2])
        # one inequality per representative b in e1 ∩ e2
        for v in range(1, inst.n + 1):
            has = (B >> np.uint64(v - 1)) & np.uint64(1) == 1
            if has.any():
                k = int(has.sum())
                out_f.append(np.full(k, f)); out_e1.append(e1[has]); out_e2.append(e2[has])
                out_b.append(np.full(k, v)); out_U.append(U[has])
    cat = lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt)
    return (cat(out_f, np.int64), cat(out_e1, np.int64), cat(out_e2, np.int64),
            cat(out_b, np.int64), cat(out_U, np.uint64))


def family_matrix(inst, fam):
    """Sparse rows a z <= rhs over variables (z_1..z_n, z_e1..z_em), matching build_standard_linearization."""
    f, e1, e2, b, U = fam
    n, k = inst.n, f.size
    rows, cols, vals = [], [], []
    r = np.arange(k)
    rows += [r, r]; cols += [n + e1, n + f]; vals += [np.ones(k), -np.ones(k)]
    s = e2 >= 0
    rows.append(r[s]); cols.append(n + e2[s]); vals.append(np.ones(s.sum()))
    s = b > 0
    rows.append(r[s]); cols.append(b[s] - 1); vals.append(-np.ones(s.sum()))
    rhs = np.zeros(k)
    for v in range(1, n + 1):
        s = ((U >> np.uint64(v - 1)) & np.uint64(1)) == 1
        rows.append(r[s]); cols.append(np.full(s.sum(), v - 1)); vals.append(np.ones(s.sum()))
        rhs += s
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(k, n + inst.m))
    return A, rhs


def in_family(inst, cut):
    """Check a cut dict against the definition of F_2 (independent of the separator's logic)."""
    S = [set(e) for e in inst.edges]
    f, F, reps, U = cut["f"], list(cut["F"]), list(cut["reps"]), set(cut["U"])
    if f in F or len(set(F)) != len(F) or len(F) not in (1, 2):
        return False
    if U != S[f] - set().union(*(S[e] for e in F)):
        return False
    if len(F) == 1:
        return not reps and len(S[f] & S[F[0]]) >= 2
    e1, e2 = F
    if len(reps) != 1 or reps[0] not in (S[e1] & S[e2]):     # tree edge e1-e2 with b in e1 ∩ e2
        return False
    if len(S[f] & S[e1]) >= 2 or len(S[f] & S[e2]) >= 2:      # 2-cycle through f
        return True
    return any(len({a, b, c}) == 3                            # 3-cycle f, e1, e2 (distinct vertices)
               for a in S[f] & S[e1] for b in S[e1] & S[e2] for c in S[e2] & S[f])


def family_violation(inst, fam, zv, ze):
    """Violation of every inequality of the family at (zv, ze), without building the matrix."""
    f, e1, e2, b, U = fam
    viol = ze[e1] - ze[f]
    viol += np.where(e2 >= 0, ze[np.maximum(e2, 0)], 0.0)
    viol -= np.where(b > 0, zv[np.maximum(b, 0)], 0.0)
    for v in range(1, inst.n + 1):
        bit = ((U >> np.uint64(v - 1)) & np.uint64(1)).astype(np.float64)
        viol += bit * (zv[v] - 1.0)            # + z_v on the left, + 1 on the right-hand side
    return viol


def lp_value(inst, A=None, rhs=None, cuts=(), threads=6):
    model, zv, ze = ss.build_standard_linearization(inst, binary=False, threads=threads)
    if A is not None:
        model.addMConstr(A, model.getVars(), "<", rhs)
    for c in cuts:
        lhs, r = ss.cut_expression(c, zv, ze)
        model.addConstr(lhs <= r)
    model.optimize()
    assert model.Status == GRB.OPTIMAL
    val = model.ObjVal
    model.dispose()
    return val


def verify(n, r, max_rows=6_000_000):
    inst = bi.load_instance(n, r)
    print(f"\n=== {inst.name}  (n={inst.n}, m={inst.m})", flush=True)
    t = time.perf_counter()
    loop = ss.root_cutting_loop(inst, threads=6, time_limit=1e12, max_rounds=10**6,
                                stall_rounds=10**9, return_point=True)
    print(f"  cutting loop: LP_loop={loop['lp_st']:.6f}  stop={loop['stop_reason']}  rounds={loop['rounds']}  "
          f"cuts generated={loop['cuts_generated']}  kept={len(loop['cuts'])}  ({time.perf_counter() - t:.1f}s)")
    assert loop["stop_reason"] == "no_violated_cut"

    t = time.perf_counter()
    fam = enumerate_family(inst)
    size = fam[0].size
    n_len2 = int((fam[2] < 0).sum())
    print(f"  full family F_2: {size:,} inequalities ({n_len2:,} with |F|=1, {size - n_len2:,} with |F|=2)"
          f"  ({time.perf_counter() - t:.1f}s)")
    zv, ze = loop["point"]
    viol = family_violation(inst, fam, zv, ze)
    print(f"  max violation of z* over the whole family: {viol.max():.2e}")

    # are all cuts kept by the loop members of the family? (checked against the definition)
    outside = [c for c in loop["cuts"] if not in_family(inst, c)]
    print(f"  kept cuts not in the family (by definition): {len(outside)}")

    lp_kept = lp_value(inst, cuts=loop["cuts"])
    print(f"  LP with kept cuts only:  {lp_kept:.6f}")
    if size <= max_rows:
        t = time.perf_counter()
        A, rhs = family_matrix(inst, fam)
        # consistency of the two evaluations of the family
        z = np.concatenate([zv[1:], ze])
        assert np.allclose(A @ z - rhs, viol)
        lp_full = lp_value(inst, A, rhs)
        print(f"  LP with WHOLE family:    {lp_full:.6f}  ({time.perf_counter() - t:.1f}s)")
        diff = max(abs(lp_full - loop["lp_st"]), abs(lp_kept - loop["lp_st"]))
    else:
        lp_full = None
        print(f"  (whole-family LP skipped: {size:,} rows > {max_rows:,})")
        diff = abs(lp_kept - loop["lp_st"])
    ok = viol.max() <= 1e-4 and not outside and diff <= 1e-6 * max(1.0, abs(loop["lp_st"]))
    print(f"  RESULT: {'OK' if ok else 'MISMATCH'}")
    return ok


if __name__ == "__main__":
    specs = sys.argv[1:] or ["20.5", "30.4", "35.4", "25.6"]
    results = {s: verify(*map(int, s.split("."))) for s in specs}
    print("\nsummary:", results)
