"""
Separation of the odd beta-cycle inequalities (Del Pia and Di Gregorio 2021, Definition 2) with a single
negative hyperedge E^- = {f} and a beta-cycle of length 3 ("OB2"). Used by gap_ri_ob2.py to measure the
bound of SL + RI + OB2 (article, Section 6.3).

By Proposition 2 of the article, these are exactly the spanning-tree inequalities with F = {l1, l2} and
representative b such that f, l1, l2 is a beta-cycle of length 3 satisfying condition (1)
(conditions (2)-(4) hold automatically when |E^-| = 1):
    l1 & f != {},   l2 & f != {},   b in l1 & l2,   f & l1 & l2 = {}        (so b is not in f)
    z_l1 + z_l2 - z_b - z_f + sum_{v in U} z_v <= |U|,   U = f minus (l1 | l2).
Its violation at zbar is
    psi = zbar_l1 + zbar_l2 - zbar_b - zbar_f - sum_{v in U} (1 - zbar_v).

Example (f = {1,2,3}, l1 = {1,4}, l2 = {2,4}, b = 4, U = {3}):
    z_{14} + z_{24} - z_4 - z_{123} + z_3 <= 1.

Two separators with the cut format of st_separation.STSeparator (dicts f, F, reps, U, viol, key, plus
family="OB2"):
  OBSeparator.separate            fast and exact (top-1 hyperedge per class (b, trace), see its docstring)
  OBSeparator.separate_reference  brute force over all pairs of hyperedges meeting f (no pruning);
                                  only for checking the fast one.
"""
import numpy as np

_ONE = np.uint64(1)


class OBSeparator:
    """Exact separation of the OB2 family (see module docstring) for an instance inst.

    inst: random_instances instance (inst.n vertices 1..n, inst.edges list of vertex tuples).
    tol:  a cut is returned only if its violation exceeds tol (1e-5 in the article's loops).
    """

    def __init__(self, inst, tol=1e-5):
        self.inst = inst
        self.tol = tol
        n, edges = inst.n, inst.edges
        assert n <= 64, "bitmask representation needs n <= 64"
        self.edge_sets = [frozenset(e) for e in edges]
        self.masks = np.array([sum(1 << (v - 1) for v in e) for e in edges], dtype=np.uint64)
        inc = [[] for _ in range(n + 1)]
        for i, e in enumerate(edges):
            for v in e:
                inc[v].append(i)
        self.incident = [np.asarray(lst, dtype=np.int64) for lst in inc]

    def _neighbors(self, f, ze, prune):
        """Hyperedges other than f that meet f; with prune, only those with ze > ze[f] + tol."""
        nb = np.unique(np.concatenate([self.incident[v] for v in self.inst.edges[f]]))
        nb = nb[nb != f]
        if prune:
            nb = nb[ze[nb] > ze[f] + self.tol]
        return nb

    def _emit(self, f, local, skip, max_per_f, found):
        """Append to found the (at most max_per_f) most violated cuts of local {F: (viol, reps)} for f."""
        taken = 0
        for F, (viol, reps) in sorted(local.items(), key=lambda t: -t[1][0]):
            key = (int(f), frozenset(F), reps)
            if key in skip:
                continue
            U = self.edge_sets[f].difference(*[self.edge_sets[e] for e in F])
            found.append(dict(f=int(f), F=F, reps=reps, U=tuple(sorted(U)), viol=viol, key=key, family="OB2"))
            taken += 1
            if taken >= max_per_f:
                break

    def separate(self, zv_val, ze_val, max_per_f=3, skip=None):
        """Violated OB2 cuts at (zv_val, ze_val), at most max_per_f per f, sorted by decreasing violation.

        zv_val: array (n+1,), zv_val[v] for v = 1..n; ze_val: array (m,).
        Exactness: by the article's Lemma lem:root (Section 5.1) every hyperedge of a violated cut has zbar_e > zbar_f, so only
        those are used. For fixed (f, b) the violation depends on l1 only through zbar_l1 and its trace
        S1 = l1 & f, and the conditions only through S1 (S1 != {}, S1 & S2 = {}, b in l1). So replacing
        l1 by the hyperedge of largest zbar in the class (b, S1) never decreases the violation; and two
        hyperedges with disjoint nonempty traces are distinct. Hence the top-1 per class gives the
        maximum violation for every f, and some violated cut whenever one exists.
        Maximizing over b in l1 & l2 automatically picks the representative of smallest zbar_b.
          Example: f = {1,2,3}, zbar_f = 0, zbar_{14} = zbar_{24} = 2/3, zbar_4 = 2/3, zbar_3 = 1
          -> violation 2/3 + 2/3 - 2/3 - 0 - 0 = 2/3, cut z_{14} + z_{24} - z_4 - z_{123} + z_3 <= 1.
        """
        zv = np.asarray(zv_val, dtype=np.float64)
        ze = np.asarray(ze_val, dtype=np.float64)
        skip = skip or set()
        found = []
        for f in np.flatnonzero(ze < 1.0 - self.tol):
            fv = self.inst.edges[f]
            nb = self._neighbors(f, ze, prune=True)
            if nb.size < 2:
                continue
            pos = {v: k for k, v in enumerate(fv)}               # local bit of each vertex of f
            k = len(fv)
            pen = np.zeros(1 << k)                               # pen[S] = sum_{v in f, v not in S} (1 - zbar_v)
            for S in range(1 << k):
                pen[S] = sum(1.0 - zv[v] for v in fv if not (S >> pos[v]) & 1)
            best = {}                                            # b -> {S: (zbar_l, l)}
            for l in nb:
                S = 0
                outside = []
                for v in self.inst.edges[l]:
                    if v in pos:
                        S |= 1 << pos[v]
                    else:
                        outside.append(v)
                zl = ze[l]
                for b in outside:                                # b must lie outside f
                    cls = best.setdefault(b, {})
                    if S not in cls or cls[S][0] < zl:
                        cls[S] = (zl, int(l))
            zf = ze[f]
            local = {}
            for b, cls in best.items():
                if len(cls) < 2:
                    continue
                items = list(cls.items())
                for i in range(len(items)):
                    S1, (z1, l1) = items[i]
                    for j in range(i + 1, len(items)):
                        S2, (z2, l2) = items[j]
                        if S1 & S2:
                            continue
                        viol = z1 + z2 - zv[b] - zf - pen[S1 | S2]
                        if viol > self.tol:
                            F = (l1, l2) if l1 < l2 else (l2, l1)
                            if F not in local or local[F][0] < viol:
                                local[F] = (float(viol), (int(b),))
            if local:
                self._emit(f, local, skip, max_per_f, found)
        found.sort(key=lambda c: -c["viol"])
        return found

    def separate_reference(self, zv_val, ze_val, max_per_f=3, skip=None):
        """Brute force: all pairs {l1, l2} of hyperedges meeting f (no pruning by zbar), vectorized.

        Same output format as separate(). Used only to check separate(): for every f the largest
        violation must coincide. The representative is argmin_{v in l1 & l2} zbar_v (lowest set bit
        after re-indexing the vertices by increasing zbar).
          Example: on the point of separate()'s docstring it returns the same cut with violation 2/3.
        """
        n = self.inst.n
        zv0 = np.asarray(zv_val[1:], dtype=np.float64)
        ze = np.asarray(ze_val, dtype=np.float64)
        M = self.masks
        order = np.argsort(zv0, kind="stable")
        rank = np.empty(n, dtype=np.int64)
        rank[order] = np.arange(n)
        R = np.zeros_like(M)
        for v in range(n):
            R |= ((M >> np.uint64(v)) & _ONE) << np.uint64(rank[v])
        zsorted = zv0[order]
        ctz = lambda x: np.log2((x & (~x + _ONE)).astype(np.float64)).astype(np.int64)
        skip = skip or set()
        found = []
        for f in range(len(M)):
            nb = self._neighbors(f, ze, prune=False)
            if nb.size < 2:
                continue
            Mf = M[f]
            i1, i2 = np.triu_indices(nb.size, 1)
            a, b = nb[i1], nb[i2]
            inter = M[a] & M[b]
            ok = (inter != 0) & ((inter & Mf) == 0)              # l1 & l2 != {}, f & l1 & l2 = {}
            if not ok.any():
                continue
            a, b = a[ok], b[ok]
            interR = R[a] & R[b]
            U = Mf & ~(M[a] | M[b])
            pen = np.zeros(a.size)
            for v in self.inst.edges[f]:
                pen += ((U >> np.uint64(v - 1)) & _ONE).astype(np.float64) * (1.0 - zv0[v - 1])
            viol = ze[a] + ze[b] - zsorted[ctz(interR)] - ze[f] - pen
            sel = np.flatnonzero(viol > self.tol)
            if sel.size == 0:
                continue
            reps = order[ctz(interR[sel])] + 1
            local = {}
            for j, rv in zip(sel, reps):
                local[(int(a[j]), int(b[j]))] = (float(viol[j]), (int(rv),))
            self._emit(f, local, skip, max_per_f, found)
        found.sort(key=lambda c: -c["viol"])
        return found
