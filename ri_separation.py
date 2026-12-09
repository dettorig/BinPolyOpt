"""
Running-intersection (RI) and flower inequalities for the multilinear polytope, and their exact
separation for hypergraphs of fixed rank, following

  [DKS] A. Del Pia, A. Khajavirad, N. V. Sahinidis, "On the impact of running intersection
        inequalities for globally solving polynomial optimization problems",
        Math. Prog. Comp. (2020), doi 10.1007/s12532-019-00169-z   (Del Pia et al. 20.pdf)

Definition [DKS, Def. 1]. Let e0 in E (the center) and e_k, k in K, edges of E (the neighbors) with
  (i)   |e0 ∩ e_k| >= 2 for all k in K,
  (ii)  e0 ∩ e_k is not contained in e0 ∩ e_k' for any distinct k, k' in K,
  (iii) the sets e0 ∩ e_k, k in K, have the running intersection property, i.e. there is an ordering
        p_1, ..., p_t of them such that for every s >= 2 there is j < s with
        p_s ∩ (p_1 ∪ ... ∪ p_{s-1}) ⊆ p_j   [DKS, eq. (3)].
For such an ordering N(p_1) = ∅ and N(p_s) = p_s ∩ (p_1 ∪ ... ∪ p_{s-1}) [DKS, eq. (4)]. For every k
with N(e0 ∩ e_k) != ∅ pick a node w_k in N(e0 ∩ e_k). The running intersection inequality is
[DKS, eq. (5)]

    - sum_{k: N(e0∩e_k) != ∅} z_{w_k} + sum_{v in e0 \\ ∪_k e_k} z_v + sum_k z_{e_k} - z_{e0} <= ω - 1,
    ω = |e0 \\ ∪_k e_k| + |{k in K : N(e0 ∩ e_k) = ∅}|.

Flower inequalities [DKS, eq. (6)] are the special case N(e0 ∩ e_k) = ∅ for all k, i.e. the sets
e0 ∩ e_k are pairwise disjoint:

    sum_{v in e0 \\ ∪_k e_k} z_v + sum_k z_{e_k} - z_{e0} <= |e0 \\ ∪_k e_k| + |K| - 1.

With one neighbor both coincide with the spanning-tree inequality with F = {e_1}.

Exact separation [DKS, Sect. 4]:
  * Prop. 1: for a center e0 and every f ⊆ e0 with |f| >= 2, among the edges e != e0 with
    e ∩ e0 = f only one maximising zbar_e is needed, and each w_k can be taken minimising zbar over
    N(e0 ∩ e_k): the resulting inequality is violated at least as much (the "separation system").
  * Lemma 1: an RI inequality centered at e0 has at most |e0| - 1 neighbors.
So for each center it suffices to enumerate the families of at most |e0| - 1 subsets f ⊆ e0,
|f| >= 2, that satisfy (ii) and (iii) (with DKS: q = min(r, 4) >= |e0| - 1 on rank-4 instances,
i.e. all RI inequalities). These families depend only on |e0| and are enumerated once ("patterns").
DKS note that the system of RI inequalities with given center and neighbors does not depend on the
running intersection ordering; we nevertheless evaluate every valid ordering (at most 3! per family
for |e0| <= 4) and keep the best, which costs little and does not rely on that fact.

Cuts are returned in the format of st_separation (dict with f = center, F = neighbors, reps = the
nodes w_k, U = e0 \\ ∪ e_k, rhs, viol, key), so the same cutting loop and MIP code can use them.
"""
import functools
import itertools

import numpy as np

_ONE = np.uint64(1)


def _popcount(x):
    return bin(x).count("1")


@functools.lru_cache(maxsize=None)          # k = 6 takes ~2 min; the arrays are read-only
def ri_patterns(k, flower=False):
    """
    All admissible neighbor patterns for a center with k nodes (local node j <-> bit j).
    Returns arrays FAM (R, k-1) neighbor masks (0-padded), NM (R, k-1) the sets N(e0 ∩ e_k) of the
    same neighbors for one valid ordering, NE (R,) number of neighbors with N = ∅, UM (R,) mask of
    e0 \\ ∪ e_k, FID (R,) index of the family (rows of one family differ only by the ordering).
    """
    full = (1 << k) - 1
    subsets = [s for s in range(1, 1 << k) if _popcount(s) >= 2]          # condition (i)
    t_max = max(k - 1, 1)                                                  # Lemma 1
    rows, fid = [], 0
    for t in range(1, t_max + 1):
        for fam in itertools.combinations(subsets, t):
            if any(a & b == a for a, b in itertools.permutations(fam, 2)):     # (ii): a ⊆ b
                continue
            if flower and any(a & b for a, b in itertools.combinations(fam, 2)):
                continue
            covered = 0
            for a in fam:
                covered |= a
            seen = set()
            for perm in itertools.permutations(fam):
                union, N, ok = 0, [], True
                for s, p in enumerate(perm):
                    inter = p & union
                    if s > 0 and not any(inter & q == inter for q in perm[:s]):   # (iii), eq. (3)
                        ok = False
                        break
                    N.append(inter)
                    union |= p
                if not ok:
                    continue
                nmap = dict(zip(perm, N))
                key = tuple(nmap[a] for a in fam)
                if key in seen:
                    continue
                seen.add(key)
                rows.append((fam, key, sum(1 for x in N if x == 0), full & ~covered, fid))
            if seen:
                fid += 1
    R, w = len(rows), t_max
    FAM = np.zeros((R, w), dtype=np.int64)
    NM = np.zeros((R, w), dtype=np.int64)
    NE = np.zeros(R, dtype=np.int64)
    UM = np.zeros(R, dtype=np.int64)
    FID = np.zeros(R, dtype=np.int64)
    for i, (fam, nm, ne, um, f) in enumerate(rows):
        FAM[i, :len(fam)] = fam
        NM[i, :len(nm)] = nm
        NE[i], UM[i], FID[i] = ne, um, f
    return FAM, NM, NE, UM, FID


class RISeparator:
    """Exact separation of running-intersection inequalities (flower=True: flower inequalities)."""

    def __init__(self, inst, flower=False, tol=1e-6, chunk=2048):
        self.inst, self.flower, self.tol, self.chunk = inst, flower, tol, chunk
        edges, n = inst.edges, inst.n
        assert n <= 64, "bitmask representation needs n <= 64"
        m = len(edges)
        self.kmax = kmax = max(len(e) for e in edges)
        assert kmax <= 6, "patterns are enumerated explicitly: small edges only"
        self.C = 1 << kmax
        self.verts = np.full((m, kmax), -1, dtype=np.int64)
        for i, e in enumerate(edges):
            self.verts[i, :len(e)] = e
        M = np.zeros(m, dtype=np.uint64)
        for i, e in enumerate(edges):
            M[i] = np.uint64(sum(1 << (v - 1) for v in e))
        inc = [[] for _ in range(n + 1)]
        for i, e in enumerate(edges):
            for v in e:
                inc[v].append(i)
        inc = [np.asarray(x, dtype=np.int64) for x in inc]
        # pairs (center e0, edge e, local mask f = e ∩ e0) with |f| >= 2: z-independent, built once
        P0, P1, PF = [], [], []
        for e0, ev in enumerate(edges):
            cand = np.unique(np.concatenate([inc[v] for v in ev]))
            cand = cand[cand != e0]
            loc = np.zeros(cand.size, dtype=np.int64)
            for j, v in enumerate(ev):
                loc |= ((M[cand] >> np.uint64(v - 1)) & _ONE).astype(np.int64) << j
            two = (loc & (loc - 1)) != 0
            P0.append(np.full(two.sum(), e0)); P1.append(cand[two]); PF.append(loc[two])
        self.P0, self.P1, self.PF = (np.concatenate(P0), np.concatenate(P1), np.concatenate(PF))
        self.pkey = self.P0 * self.C + self.PF
        sizes = np.array([len(e) for e in edges])
        self.groups = {k: np.flatnonzero(sizes == k) for k in range(2, kmax + 1) if (sizes == k).any()}
        self.patterns = {k: ri_patterns(k, flower) for k in self.groups}

    def separate(self, zv_val, ze_val, max_per_f=3, skip=None):
        """
        Most violated RI (or flower) inequalities at (zv_val, ze_val), at most max_per_f per center
        (the most violated one for each center is always included). zv_val: array (n+1,), ze_val: (m,).
        """
        zv = np.asarray(zv_val, dtype=np.float64)
        ze = np.asarray(ze_val, dtype=np.float64)
        tol, C, m = self.tol, self.C, self.inst.m
        skip = skip or set()
        kind = "flower" if self.flower else "ri"
        # Prop. 1: best neighbor per (center, f)
        best = np.full(m * C, -np.inf)
        best_id = np.full(m * C, -1, dtype=np.int64)
        if self.pkey.size:
            o = np.lexsort((-ze[self.P1], self.pkey))
            ks = self.pkey[o]
            first = o[np.r_[True, ks[1:] != ks[:-1]]]
            best[self.pkey[first]] = ze[self.P1[first]]
            best_id[self.pkey[first]] = self.P1[first]
        best = best.reshape(m, C)
        best_id = best_id.reshape(m, C)
        best[:, 0] = 0.0                                      # padding column of the patterns
        found = []
        for k, E0all in self.groups.items():
            FAM, NM, NE, UM, FID = self.patterns[k]
            if FAM.shape[0] == 0:
                continue
            S = 1 << k
            bits = [[j for j in range(k) if (s >> j) & 1] for s in range(S)]
            for st in range(0, E0all.size, self.chunk):
                E0 = E0all[st:st + self.chunk]
                V = self.verts[E0, :k]
                Z = zv[V]                                     # (B, k)
                minN = np.zeros((E0.size, S))
                argN = np.full((E0.size, S), -1, dtype=np.int64)
                pen = np.zeros((E0.size, S))
                for s in range(S):
                    if bits[s]:
                        a = np.argmin(Z[:, bits[s]], axis=1)
                        minN[:, s] = Z[np.arange(E0.size), np.asarray(bits[s])[a]]
                        argN[:, s] = V[np.arange(E0.size), np.asarray(bits[s])[a]]
                    if bits[s]:                               # penalty of the uncovered set s
                        pen[:, s] = (1.0 - Z[:, bits[s]]).sum(axis=1)
                bv = best[E0][:, :S]
                # violation = lhs - rhs = sum z_ek - z_e0 - sum z_wk - sum_U (1 - z_v) - (#{N_k = ∅} - 1)
                viol = (bv[:, FAM].sum(axis=2) - ze[E0][:, None] - minN[:, NM].sum(axis=2)
                        - pen[:, UM] - (NE - 1)[None, :])
                rows = np.flatnonzero((viol > tol).any(axis=1))
                for b in rows:
                    e0 = int(E0[b])
                    order = np.argsort(-viol[b], kind="stable")
                    taken, fams = 0, set()
                    for r in order:
                        v = float(viol[b, r])
                        if v <= tol or taken >= max_per_f:
                            break
                        if FID[r] in fams:                    # another ordering of a family already taken
                            continue
                        fams.add(FID[r])
                        F = tuple(sorted(int(best_id[e0, f]) for f in FAM[r] if f))
                        reps = tuple(sorted(int(argN[b, s]) for s in NM[r] if s))
                        key = (kind, e0, frozenset(F), reps)
                        if key in skip:
                            continue
                        U = tuple(int(V[b, j]) for j in range(k) if (UM[r] >> j) & 1)
                        found.append(dict(f=e0, F=F, reps=reps, U=U, rhs=len(U) + int(NE[r]) - 1,
                                          viol=v, key=key, family=kind))
                        taken += 1
        found.sort(key=lambda c: -c["viol"])
        return found
