"""
Tests of ri_separation.py (running-intersection and flower inequalities, Del Pia-Khajavirad-Sahinidis).

The reference is a naive enumeration straight from [DKS, Def. 1]: for every center e0, every set of
neighbors (any edges, not only the best per intersection; up to 5 neighbors, not using Lemma 1)
satisfying (i)-(iii), every valid running intersection ordering and every choice of w_k in N_k.
  1. validity: every naively generated inequality holds at all binary points, and is tight at some
     binary point (checks the reading of eq. (5): a right-hand side one too large would never be tight);
  2. exactness: per center, the largest violation found by RISeparator equals the naive maximum,
     on random hypergraphs and on bern instances (random SL points and LP points of the RI loop);
  3. every cut returned by RISeparator is in the naive family and its violation is recomputed;
  4. cutting loops on bern instances: LP_SL <= LP_flower <= LP_RI, and ST |F| <= 3 staged = unstaged.

  python verify_ri_separation.py            # random hypergraphs + bern20.5, bern25.6
"""
import itertools
import sys
import time

import numpy as np

import bern_instances as bi
import ri_separation as rs
import st_separation as ss


def naive_family(inst, e0, flower, max_t=5):
    """All RI (or flower) inequalities centered at e0, as cut dicts, from Definition 1."""
    S0 = set(inst.edges[e0])
    cands = [e for e in range(inst.m) if e != e0 and len(S0 & set(inst.edges[e])) >= 2]   # (i)
    out = []
    for t in range(1, min(max_t, len(cands)) + 1):
        for K in itertools.combinations(cands, t):
            I = [frozenset(S0 & set(inst.edges[e])) for e in K]
            if any(I[a] <= I[b] for a in range(t) for b in range(t) if a != b):              # (ii)
                continue
            if flower and any(I[a] & I[b] for a in range(t) for b in range(a + 1, t)):
                continue
            U = tuple(sorted(S0 - set().union(*I)))
            for perm in itertools.permutations(range(t)):
                union, N, ok = set(), {}, True
                for s, a in enumerate(perm):
                    inter = I[a] & union
                    if s > 0 and not any(inter <= I[b] for b in perm[:s]):                   # (iii)
                        ok = False
                        break
                    N[a] = inter
                    union |= I[a]
                if not ok:
                    continue
                nonempty = [a for a in range(t) if N[a]]
                n_empty = t - len(nonempty)
                for w in itertools.product(*[sorted(N[a]) for a in nonempty]):
                    out.append(dict(f=e0, F=tuple(sorted(K)), reps=tuple(sorted(w)), U=U,
                                    rhs=len(U) + n_empty - 1))
    return out


def violation(cut, zv, ze):
    return (sum(ze[e] for e in cut["F"]) - ze[cut["f"]] - sum(zv[w] for w in cut["reps"])
            + sum(zv[v] for v in cut["U"]) - cut["rhs"])


def sl_point(n, edges, rng, mode):
    """A random point of the standard linearization (many ties for 'grid' / 'half')."""
    if mode == "grid":
        zv = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=n + 1)
    elif mode == "half":
        zv = rng.choice([0.0, 0.5, 1.0], size=n + 1, p=[.15, .7, .15])
    else:
        zv = rng.random(n + 1)
    zv[0] = 0.0
    ze = np.empty(len(edges))
    for i, e in enumerate(edges):
        lo, hi = max(0.0, sum(zv[v] for v in e) - len(e) + 1), min(zv[v] for v in e)
        r = rng.random()
        ze[i] = hi if r < 0.4 else lo if r < 0.5 else lo + (hi - lo) * rng.random()
    return zv, ze


def compare(inst, fams, zv, ze, st, tol=1e-7):
    for flower in (False, True):
        sep = rs.RISeparator(inst, flower=flower, tol=tol)
        cuts = sep.separate(zv, ze, max_per_f=10**9)
        got = np.full(inst.m, -np.inf)
        for c in cuts:
            st["cuts"] += 1
            sig = (c["F"], c["reps"], c["U"], c["rhs"])
            if sig not in fams[flower][c["f"]][1]:
                st["not_in_family"] += 1
            if abs(violation(c, zv, ze) - c["viol"]) > 1e-9:
                st["bad_viol"] += 1
            got[c["f"]] = max(got[c["f"]], c["viol"])
        for e0 in range(inst.m):
            want = max((violation(c, zv, ze) for c in fams[flower][e0][0]), default=-np.inf)
            if want <= tol + 1e-9 and got[e0] == -np.inf:
                continue
            st["centers_compared"] += 1
            if abs(want - got[e0]) > 1e-9:
                st["mismatch"] += 1


def families(inst):
    out = {}
    for flower in (False, True):
        out[flower] = []
        for e0 in range(inst.m):
            fam = naive_family(inst, e0, flower)
            out[flower].append((fam, {(c["F"], c["reps"], c["U"], c["rhs"]) for c in fam}))
    return out


def new_stats():
    return dict(points=0, cuts=0, centers_compared=0, mismatch=0, not_in_family=0, bad_viol=0)


if __name__ == "__main__":
    FAILED = False
    for k in (2, 3, 4):
        for flower in (False, True):
            FAM, NM, NE, UM, FID = rs.ri_patterns(k, flower)
            print(f"patterns |e0|={k} {'flower' if flower else 'RI':6s}: {FID.max() + 1 if FID.size else 0} "
                  f"neighbor families, {FAM.shape[0]} (family, ordering) rows")

    rng = np.random.default_rng(11)
    print("\n1) validity and tightness of the naively generated family (random hypergraphs)", flush=True)
    insts = []
    for it in range(300):
        n = int(rng.integers(5, 10)); m = int(rng.integers(5, 13))
        E = set()
        while len(E) < m:
            kk = int(rng.integers(2, 5))
            E.add(tuple(sorted(rng.choice(np.arange(1, n + 1), size=kk, replace=False).tolist())))
        insts.append(bi.Instance(name=f"r{it}", n=n, edges=sorted(E), cost=[0] * m))
    tot = viol_cnt = not_tight = multi = 0
    for inst in insts:
        cuts = [c for e0 in range(inst.m) for c in naive_family(inst, e0, flower=False)]
        if not cuts:
            continue
        nv, nt = ss.verify_cuts_bruteforce(inst, cuts)
        tot += len(cuts); viol_cnt += nv; not_tight += len(cuts) - nt
        multi += sum(len(c["F"]) >= 2 for c in cuts)
    print(f"   {tot} inequalities ({multi} with >= 2 neighbors): {viol_cnt} invalid, {not_tight} never tight")
    FAILED |= bool(viol_cnt or not_tight)

    print("\n2-3) separator vs naive enumeration, random hypergraphs", flush=True)
    st = new_stats()
    for inst in insts:
        fams = families(inst)
        for mode in ("grid", "half", "unif"):
            for _ in range(3):
                zv, ze = sl_point(inst.n, inst.edges, rng, mode)
                compare(inst, fams, zv, ze, st)
                st["points"] += 1
    print("  ", st, flush=True)
    FAILED |= bool(st["mismatch"] or st["not_in_family"] or st["bad_viol"])

    print("\n2-4) bern instances", flush=True)
    for spec in sys.argv[1:] or ["20.5", "25.6"]:
        n, r = map(int, spec.split("."))
        inst = bi.load_instance(n, r)
        t = time.perf_counter()
        fams = families(inst)
        st = new_stats()
        for mode in ("grid", "half", "unif"):
            zv, ze = sl_point(inst.n, inst.edges, rng, mode)
            compare(inst, fams, zv, ze, st)
            st["points"] += 1
        for fam in ("ri", "flower"):
            for rounds in (0, 1, 3):
                loop = ss.root_cutting_loop(inst, threads=6, family=fam, max_rounds=rounds, time_limit=1e9,
                                            stall_rounds=10**9, return_point=True)
                compare(inst, fams, *loop["point"], st)
                st["points"] += 1
        print(f"   {inst.name}: {st}  ({time.perf_counter() - t:.0f}s)", flush=True)
        res = {}
        for name, kw in [("flower", dict(family="flower")), ("ri", dict(family="ri")),
                         ("st2", dict(family="st", max_F=2)), ("st3 staged", dict(family="st", max_F=3)),
                         ("st3 unstaged", dict(family="st", max_F=3, staged=False))]:
            t = time.perf_counter()
            loop = ss.root_cutting_loop(inst, threads=6, time_limit=1e12, max_rounds=10**6,
                                        stall_rounds=10**9, **kw)
            res[name] = loop["lp_st"]
            ok = ""
            if inst.n <= 24 and loop["cuts"]:
                nv, _ = ss.verify_cuts_bruteforce(inst, loop["cuts"])
                ok = f" invalid kept cuts={nv}"
            print(f"     {name:13s} LP={loop['lp_st']:.4f} (SL {loop['lp_sl']:.4f}) stop={loop['stop_reason']} "
                  f"rounds={loop['rounds']} kept={len(loop['cuts'])}{ok} {time.perf_counter() - t:.1f}s",
                  flush=True)
        sl = loop["lp_sl"]
        order_ok = sl <= res["flower"] + 1e-6 <= res["ri"] + 2e-6
        staged_ok = abs(res["st3 staged"] - res["st3 unstaged"]) <= 1e-6 * max(1, abs(sl))
        print(f"     checks: SL <= flower <= RI: {order_ok};  ST3 staged = unstaged: {staged_ok}")
        FAILED |= not (order_ok and staged_ok) or st["mismatch"] or st["not_in_family"] or st["bad_viol"]
    print("ALL TESTS PASSED" if not FAILED else "SOME TESTS FAILED")
    sys.exit(1 if FAILED else 0)
