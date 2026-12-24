"""
Spanning-tree (ST) inequalities for the multilinear polytope: separation and root cutting loop.

For f in E, a nonempty F subset of E \\ {f} and a spanning tree T of the intersection graph I(F),
with one representative vertex v_{e e'} in e ∩ e' per tree edge (thesis, Theorem 2):

    sum_{e in F} z_e - sum_{{e,e'} in T} z_{v_{e e'}} - z_f + sum_{v in U_f} z_v <= |U_f|,
    U_f = f \\ union(F).

The family is restricted to F = E(C) \\ {f} for short Berge-cycles C through f:
  length 2: F = {e} with |f ∩ e| >= 2               (T has no edges)
  length 3: F = {e1, e2}, e1 ∩ e2 != ∅,  and H = (f, e1, e2) has a Berge-cycle through f
            (T is the single edge e1-e2)
For fixed (f, F) the most violated choice of representative is argmin_{v in e1∩e2} zbar_v
(any representative gives a valid inequality, thesis §2.6).

Exact separation for length 3 without enumerating pairs. Write S_i = e_i ∩ f. For a
representative b in e1 ∩ e2 the violation is
    zbar_e1 + zbar_e2 - zbar_b - zbar_f - sum_{v in f \\ (S_1 ∪ S_2)} (1 - zbar_v),
and the Berge-cycle condition through f fails iff S_1 = S_2 = {p} for a single vertex p.
Both the penalty and the cycle condition depend only on (S_1, S_2), at most 16 x 16 cases.
Hence for every (f, b, S) only the two edges with the largest zbar_e matter: keeping them and
combining all pairs of classes gives the maximum violation over all triples (f, e1, e2).
Pruning (exact): z_e <= z_v for v in e gives violation <= min(zbar_e1, zbar_e2) - zbar_f, so
only edges with zbar_e > zbar_f are considered.

Optionally (max_F=3) also |F| = 3, see STSeparator._separate_F3, and (max_F=4) |F| = 4, see
STSeparator._separate_F4. Key fact used there: if I(F) is connected, H = {f} ∪ F contains a
Berge-cycle through f iff |C_f| = |f ∩ union(F)| >= 2.
"""
import time

import numpy as np
import gurobipy as gp
from gurobipy import GRB

_ONE = np.uint64(1)


# ----------------------------------------------------------------------------- models

def build_standard_linearization(inst, binary, threads=None, output=False):
    """Standard linearization of inst. Returns (model, zv dict 1..n, ze list aligned with inst.edges)."""
    env_params = {} if output else {"OutputFlag": 0}
    m = gp.Model(inst.name)
    for k, v in env_params.items():
        m.setParam(k, v)
    if threads is not None:
        m.setParam("Threads", threads)
    vtype = GRB.BINARY if binary else GRB.CONTINUOUS
    zv = {v: m.addVar(lb=0.0, ub=1.0, vtype=vtype, name=f"v{v}") for v in range(1, inst.n + 1)}
    ze = [m.addVar(lb=0.0, name="e" + "_".join(map(str, e))) for e in inst.edges]
    for e, z in zip(inst.edges, ze):
        for v in e:
            m.addConstr(z <= zv[v])                                   # delta_{v,e}
        m.addConstr(gp.quicksum(zv[v] for v in e) - z <= len(e) - 1)  # epsilon_e
    obj = gp.LinExpr(inst.const)
    obj.addTerms(list(inst.cost), ze)
    for v, c in inst.lin.items():
        obj.addTerms(c, zv[v])
    m.setObjective(obj, GRB.MINIMIZE)
    m.update()
    return m, zv, ze


def cut_rhs(cut):
    """Right-hand side of a cut dict: |U| for ST cuts, explicit 'rhs' for RI / flower cuts."""
    return cut.get("rhs", len(cut["U"]))


def cut_expression(cut, zv, ze):
    """Gurobi expression (lhs, rhs) of a cut dict produced by a separator (ST, RI or flower)."""
    lhs = gp.LinExpr()
    for e in cut["F"]:
        lhs.addTerms(1.0, ze[e])
    lhs.addTerms(-1.0, ze[cut["f"]])
    for v in cut["reps"]:
        lhs.addTerms(-1.0, zv[v])
    for v in cut["U"]:
        lhs.addTerms(1.0, zv[v])
    return lhs, cut_rhs(cut)


def cut_to_string(cut, inst):
    name = lambda i: "e" + "".join(map(str, inst.edges[i])) if inst.n < 10 else "e" + "_".join(map(str, inst.edges[i]))
    terms = [f"+z[{name(e)}]" for e in cut["F"]] + [f"-z[v{v}]" for v in cut["reps"]]
    terms += [f"-z[{name(cut['f'])}]"] + [f"+z[v{v}]" for v in cut["U"]]
    return " ".join(terms) + f" <= {cut_rhs(cut)}"


# ----------------------------------------------------------------------------- separation

class STSeparator:
    """Separation of ST inequalities from Berge-cycles of length 2 and 3 through f."""

    def __init__(self, inst, max_neighbors=None, tol=1e-6, max_middles=None, private_leaves=False):
        """
        private_leaves=False (default, used for all published results): a leaf of T must meet f.
        private_leaves=True: every leaf of T must have a private vertex of f, that is, a vertex of f in
        no other hyperedge of F (article, third rule of Section 5.1; exact by Proposition 5, since a
        leaf without private vertex can be deleted without decreasing the violation). Applies to
        |F| = 2 and |F| = 3 (not to the |F| = 4 code).
          Example, f = {1,2,3}: leaves with traces {1} and {1,2} are combined only if
          private_leaves=False ({1} has no private vertex); traces {1} and {2,3} in both cases.
        self.stats counts the evaluated candidates (see separate), for comparing the two rules.
        """
        self.inst = inst
        self.tol = tol
        self.private_leaves = private_leaves
        self.stats = dict(f2_evaluated=0, f2_violated=0, f3_evaluated=0, f3_violated=0)
        self.max_neighbors = max_neighbors          # heuristic cap per f (None = exact)
        self.max_middles = max_middles              # heuristic cap on |F| = 3 middles per f (None = exact)
        self._popcount_small = np.array([bin(u).count("1") for u in range(1 << 6)])
        n, edges = inst.n, inst.edges
        assert n <= 64, "bitmask representation needs n <= 64"
        self.masks = np.zeros(len(edges), dtype=np.uint64)
        for i, e in enumerate(edges):
            mk = 0
            for v in e:
                mk |= 1 << (v - 1)
            self.masks[i] = np.uint64(mk)
        inc = [[] for _ in range(n + 1)]
        for i, e in enumerate(edges):
            for v in e:
                inc[v].append(i)
        self.incident = [np.asarray(lst, dtype=np.int64) for lst in inc]
        self.edge_sets = [frozenset(e) for e in edges]
        kmax = max(len(e) for e in edges) if edges else 0
        assert kmax <= 6, "class tables assume small hyperedges"
        self.edge_verts = np.full((len(edges), kmax), -1, dtype=np.int64)   # padded vertex lists
        for i, e in enumerate(edges):
            self.edge_verts[i, :len(e)] = e
        self._pairs_cache = {}

    @staticmethod
    def _ctz(x):
        """Index of the lowest set bit of each (nonzero) uint64 (used by separate_reference)."""
        low = x & (~x + _ONE)
        return np.log2(low.astype(np.float64)).astype(np.int64)

    def _class_pairs(self, k):
        """All pairs (c1 <= c2) of nonempty subsets of a k-set f, excluding c1 = c2 = single vertex
        (no Berge-cycle through f); with private_leaves, only the pairs in which neither set contains
        the other (each leaf has a private vertex). Returns arrays c1, c2.
          Example, k = 2 (f = {1,2}, sets as bitmasks 1={1}, 2={2}, 3={1,2}): default 4 pairs
          (1,2), (1,3), (2,3), (3,3); with private_leaves only (1,2)."""
        key = (k, self.private_leaves)
        if key not in self._pairs_cache:
            c1, c2 = [], []
            for a in range(1, 1 << k):
                for b in range(a, 1 << k):
                    if a == b and bin(a).count("1") == 1:
                        continue
                    if self.private_leaves and not ((a & ~b) and (b & ~a)):
                        continue
                    c1.append(a)
                    c2.append(b)
            self._pairs_cache[key] = (np.asarray(c1), np.asarray(c2))
        return self._pairs_cache[key]

    def _has_berge_cycle_through_f(self, f, F):
        """H = {f} ∪ F (|F| <= 2) contains a Berge-cycle through f."""
        S = self.edge_sets
        sf = S[f]
        for e in F:
            if len(sf & S[e]) >= 2:                      # 2-cycle f, e
                return True
        if len(F) == 2:
            e1, e2 = F
            A, B, C = sf & S[e1], S[e1] & S[e2], S[e2] & sf
            for a in A:
                for b in B:
                    if b == a:
                        continue
                    for c in C:
                        if c != a and c != b:
                            return True
        return False

    # --- |F| = 3
    def _separate_F3(self, f, zf, fv, nb, code, zn, pen_of, ze, zb, top=3):
        """
        Most violated |F| = 3 inequalities for a fixed f (see module docstring, part |F| = 3).

        Every spanning tree on 3 nodes is a path: a middle edge m with leaves l1, l2 attached
        through b in l1 ∩ m and c in l2 ∩ m. Rooting the tree at m,
            violation = (z_m - z_f) - pen(S_m ∪ S_1 ∪ S_2) - (z_b - z_l1) - (z_c - z_l2),
        with S = e ∩ f (the class of e) and pen(S) = sum_{v in f \\ S} (1 - z_v); the leaf costs are
        >= 0 because z_l <= z_b in the standard linearization.
          * leaves are taken among nb = {e != f : e ∩ f != ∅, z_e > z_f}: a leaf l satisfies
            violation <= z_l - z_f, and a leaf missing f is dominated by the inequality without it
            (same C_f, still connected, smaller violation);
          * middles: every m != f with z_m > z_f (violation <= z_m - z_f); m may miss f; a middle is
            then dropped when z_m - z_f - 2 lb(m) <= tol, where lb(m) = min_{b in m} (z_b - max z_l over
            the leaves l through b) bounds the cost of each of the two leaves (exact: same cuts);
          * for fixed f, b and class S the best leaves are those with the largest z_l; keeping the
            best `top` = 3 per (b, S) guarantees the best leaf different from m and from the other
            leaf is available;
          * Berge-cycle condition: with I(F) connected, H = {f} ∪ F has a Berge-cycle through f iff
            |C_f| >= 2, i.e. |S_m ∪ S_1 ∪ S_2| >= 2.
        Returns a list of (F tuple, violation, reps tuple) for the best few candidates.
        """
        n, tol, k = self.inst.n, self.tol, len(fv)
        C = 1 << k
        EV = self.edge_verts
        # top-`top` leaves per (b, class)
        verts = EV[nb]
        rows = np.repeat(np.arange(nb.size), verts.shape[1])
        bv = verts.ravel()
        ok = bv > 0
        rows, bv = rows[ok], bv[ok]
        key = bv * C + code[rows]
        val = zn[rows]
        o = np.lexsort((-val, key))
        key_s, val_s, row_s = key[o], val[o], rows[o]
        is_start = np.r_[True, key_s[1:] != key_s[:-1]]
        gstart = np.maximum.accumulate(np.where(is_start, np.arange(key_s.size), 0))
        rank = np.arange(key_s.size) - gstart
        sel = rank < top
        Tval = np.full(((n + 1) * C, top), -np.inf)
        Tid = np.full(((n + 1) * C, top), -1, dtype=np.int64)
        Tval[key_s[sel], rank[sel]] = val_s[sel]
        Tid[key_s[sel], rank[sel]] = nb[row_s[sel]]
        Tval = Tval.reshape(n + 1, C, top)
        Tid = Tid.reshape(n + 1, C, top)

        # candidate middles
        mids = np.flatnonzero(ze > zf + tol)
        mids = mids[mids != f]
        if self.max_middles is not None and mids.size > self.max_middles:
            mids = mids[np.argpartition(-ze[mids], self.max_middles - 1)[: self.max_middles]]
        if mids.size == 0:
            return []
        # attachment bound (added 2026-12): both leaves cost at least lb(m) = min over b in m of
        # (z_b - best leaf through b), so violation <= z_m - z_f - 2 lb(m); same cuts, fewer middles
        best_leaf = Tval[:, :, 0].max(axis=1)                       # (n+1,)
        EVb = np.where(EV[mids] > 0, EV[mids], 0)
        lb = (zb[EVb] - best_leaf[EVb]).min(axis=1)
        mids = mids[ze[mids] - zf - 2.0 * lb > tol]
        if mids.size == 0:
            return []
        Mm = self.masks[mids]
        code_m = np.zeros(mids.size, dtype=np.int64)
        for j, v in enumerate(fv):
            code_m |= ((Mm >> np.uint64(v - 1)) & _ONE).astype(np.int64) << j

        # cost of attaching a leaf of class S to m through b in m: z_b - z_l (inf if impossible)
        EVm = EV[mids]                                              # (K, kmax), -1 padded
        EVi = np.where(EVm > 0, EVm, 0)                             # row 0 of the tables is empty
        cost = zb[EVi][:, :, None, None] - Tval[EVi]                # (K, kmax, C, top)
        ids = Tid[EVi]
        cost[ids == mids[:, None, None, None]] = np.inf             # leaf must differ from m
        K, kmax = EVi.shape
        cost = cost.transpose(0, 2, 1, 3).reshape(K, C, kmax * top)
        ids = ids.transpose(0, 2, 1, 3).reshape(K, C, kmax * top)
        reps = np.broadcast_to(EVi[:, :, None, None], (K, kmax, C, top)).transpose(0, 2, 1, 3).reshape(K, C, -1)
        a1 = np.argmin(cost, axis=2)
        c1 = np.take_along_axis(cost, a1[..., None], 2)[..., 0]
        L1 = np.take_along_axis(ids, a1[..., None], 2)[..., 0]
        B1 = np.take_along_axis(reps, a1[..., None], 2)[..., 0]
        cost2 = np.where(ids == L1[..., None], np.inf, cost)        # second leaf of the same class
        a2 = np.argmin(cost2, axis=2)
        c2 = np.take_along_axis(cost2, a2[..., None], 2)[..., 0]
        L2 = np.take_along_axis(ids, a2[..., None], 2)[..., 0]
        B2 = np.take_along_axis(reps, a2[..., None], 2)[..., 0]

        # combine the classes of the two leaves (leaves meet f: classes 1..C-1)
        p1, p2 = self._leaf_class_pairs(k)
        same = p1 == p2
        tot = c1[:, p1] + np.where(same, c2[:, p1], c1[:, p2])
        union = code_m[:, None] | p1[None, :] | p2[None, :]
        V = ze[mids][:, None] - zf - pen_of[union] - tot
        V[self._popcount_small[union] < 2] = -np.inf               # Berge-cycle through f
        if self.private_leaves:                                     # each leaf has a private vertex
            no_priv = ((p1[None, :] & ~(code_m[:, None] | p2[None, :])) == 0) | \
                      ((p2[None, :] & ~(code_m[:, None] | p1[None, :])) == 0)
            V[no_priv] = -np.inf
        self.stats["f3_evaluated"] += int(np.isfinite(V).sum())
        flat = np.flatnonzero(V.ravel() > tol)
        self.stats["f3_violated"] += int(flat.size)
        if flat.size == 0:
            return []
        if flat.size > top:
            flat = flat[np.argpartition(-V.ravel()[flat], top - 1)[:top]]
        out = []
        for idx in flat:
            i, j = divmod(int(idx), V.shape[1])
            s1, s2 = p1[j], p2[j]
            l1, b = L1[i, s1], B1[i, s1]
            l2, c = (L2[i, s1], B2[i, s1]) if s1 == s2 else (L1[i, s2], B1[i, s2])
            F = tuple(sorted((int(l1), int(mids[i]), int(l2))))
            out.append((F, float(V[i, j]), tuple(sorted((int(b), int(c))))))
        return out

    def _leaf_class_pairs(self, k):
        """Unordered pairs (s1 <= s2) of nonempty classes of a k-set."""
        key = ("leaf", k)
        if key not in self._pairs_cache:
            p1, p2 = zip(*[(a, b) for a in range(1, 1 << k) for b in range(a, 1 << k)])
            self._pairs_cache[key] = (np.asarray(p1), np.asarray(p2))
        return self._pairs_cache[key]

    # --- |F| = 4
    def _star_triples(self, k):
        """Class triples p <= q <= r (nonempty classes of a k-set), with the rank of each leaf inside
        its class (0 = cheapest, 1 = second, 2 = third) so that equal classes use distinct leaves."""
        key = ("star", k)
        if key not in self._pairs_cache:
            rows = []
            for p in range(1, 1 << k):
                for q in range(p, 1 << k):
                    for r in range(q, 1 << k):
                        rows.append((p, q, r, 0, 1 if q == p else 0, 2 if r == q == p else 1 if r == q else 0))
            self._pairs_cache[key] = tuple(np.asarray(c) for c in zip(*rows))
        return self._pairs_cache[key]

    @staticmethod
    def _top_entries(V, tol, top):
        """Flat indices of the (at most top) largest entries of V that exceed tol."""
        flat = np.flatnonzero(V.ravel() > tol)
        if flat.size > top:
            flat = flat[np.argpartition(-V.ravel()[flat], top - 1)[:top]]
        return flat

    def _separate_F4(self, f, zf, fv, nb, code, zn, pen_of, ze, zb, rank_info, top=3, chunk=1024):
        """
        Most violated |F| = 4 inequalities for a fixed f. Every tree on 4 nodes is a star or a path:
          star  centre m, leaves l1, l2, l3:     psi = z_m - z_f - pen(C_f) - a(l1) - a(l2) - a(l3)
          path  l1 - m1 - m2 - l2, d in m1∩m2:   psi = z_m1 + z_m2 - z_d - z_f - pen(C_f) - a(l1) - a(l2)
        where a(l) = z_b - z_l >= 0 is the cost of attaching leaf l to its middle through b in l ∩ middle
        (rooting the tree at a middle; z_l <= z_b in the standard linearization).
          * middles: every edge != f with z_e > z_f (they may miss f); leaves: nb (leaf rule: a leaf
            without a private vertex of f can be removed without decreasing psi, so leaves touch f);
          * bounds (attachment costs >= 0): psi <= z_m - z_f - min a(. -> m) for every middle m, and
            psi <= z_m - z_f - 3 min a(. -> m) for a star centre;
          * for each middle m and leaf class S the 3 cheapest distinct leaves != m are kept. They are
            found among the top-4 leaves per (b, S) (at most one of the 4 is m itself). Three suffice:
            a star uses at most 3 leaves of one class, and on a path a leaf must avoid at most two
            other nodes (the other middle and the other leaf), so its best admissible choice is
            among the 3 cheapest;
          * for a path the best d is argmin_{m1∩m2} z (lowest set bit of the rank-ordered masks);
          * cycle condition: I(F) is connected, so H has a Berge-cycle through f iff |C_f| >= 2.
        Returns a list of (F tuple, violation, reps tuple) for the best few stars and paths.
        """
        n, tol, k = self.inst.n, self.tol, len(fv)
        C, T = 1 << k, 4
        EV = self.edge_verts
        pc = self._popcount_small
        R, zsorted, order = rank_info

        # top-T leaves per (b, class), as in _separate_F3
        verts = EV[nb]
        rows = np.repeat(np.arange(nb.size), verts.shape[1])
        bv = verts.ravel()
        ok = bv > 0
        rows, bv = rows[ok], bv[ok]
        key = bv * C + code[rows]
        o = np.lexsort((-zn[rows], key))
        key_s, row_s = key[o], rows[o]
        is_start = np.r_[True, key_s[1:] != key_s[:-1]]
        gstart = np.maximum.accumulate(np.where(is_start, np.arange(key_s.size), 0))
        rank = np.arange(key_s.size) - gstart
        sel = rank < T
        Tval = np.full(((n + 1) * C, T), -np.inf)
        Tid = np.full(((n + 1) * C, T), -1, dtype=np.int64)
        Tval[key_s[sel], rank[sel]] = zn[row_s[sel]]
        Tid[key_s[sel], rank[sel]] = nb[row_s[sel]]
        Tval = Tval.reshape(n + 1, C, T)
        Tid = Tid.reshape(n + 1, C, T)

        # candidate middles, pruned with a lower bound on the cheapest attachment (m itself not excluded)
        mids = np.flatnonzero(ze > zf + tol)
        mids = mids[mids != f]
        if mids.size < 2:
            return []
        best_leaf = Tval[:, :, 0].max(axis=1)                       # (n+1,)
        EVi = np.where(EV[mids] > 0, EV[mids], 0)
        lb = (zb[EVi] - best_leaf[EVi]).min(axis=1)
        keep = ze[mids] - zf - lb > tol
        mids, EVi = mids[keep], EVi[keep]
        if mids.size < 2:
            return []
        K, kmax = EVi.shape
        Mm = self.masks[mids]
        code_m = np.zeros(K, dtype=np.int64)
        for j, v in enumerate(fv):
            code_m |= ((Mm >> np.uint64(v - 1)) & _ONE).astype(np.int64) << j
        zm = ze[mids]

        # 3 cheapest distinct leaves per (middle, class): cost Lc, leaf Lid, attachment vertex Lb
        cost = zb[EVi][:, :, None, None] - Tval[EVi]                # (K, kmax, C, T)
        ids = Tid[EVi]
        cost[ids == mids[:, None, None, None]] = np.inf             # leaf must differ from its middle
        cost = cost.transpose(0, 2, 1, 3).reshape(K, C, kmax * T)
        ids = ids.transpose(0, 2, 1, 3).reshape(K, C, kmax * T)
        reps = np.broadcast_to(EVi[:, :, None, None], (K, kmax, C, T)).transpose(0, 2, 1, 3).reshape(K, C, -1)
        Lc = np.empty((K, C, 3))
        Lid = np.empty((K, C, 3), dtype=np.int64)
        Lb = np.empty((K, C, 3), dtype=np.int64)
        for r in range(3):
            a = np.argmin(cost, axis=2)[..., None]
            Lc[..., r] = np.take_along_axis(cost, a, 2)[..., 0]
            Lid[..., r] = np.take_along_axis(ids, a, 2)[..., 0]
            Lb[..., r] = np.take_along_axis(reps, a, 2)[..., 0]
            cost = np.where(ids == Lid[..., r][..., None], np.inf, cost)
        Lid[~np.isfinite(Lc)] = -1
        minA = Lc[:, :, 0].min(axis=1)
        out = []

        # ---- stars
        s = np.flatnonzero(zm - zf - 3 * minA > tol)
        if s.size:
            p, q, r, rp, rq, rr = self._star_triples(k)
            Ls = Lc[s]
            V = zm[s][:, None] - zf - (Ls[:, p, rp] + Ls[:, q, rq] + Ls[:, r, rr])
            union = code_m[s][:, None] | (p | q | r)[None, :]
            V = V - pen_of[union]
            V[pc[union] < 2] = -np.inf
            for idx in self._top_entries(V, tol, top):
                i, j = divmod(int(idx), V.shape[1])
                mi = s[i]
                trip = ((p[j], rp[j]), (q[j], rq[j]), (r[j], rr[j]))
                F = tuple(sorted([int(mids[mi])] + [int(Lid[mi, c, t]) for c, t in trip]))
                out.append((F, float(V[i, j]), tuple(sorted(int(Lb[mi, c, t]) for c, t in trip))))

        # ---- paths
        s = np.flatnonzero(zm - zf - minA > tol)
        if s.size >= 2:
            EVs = EVi[s]
            I, J = [], []
            for v in np.unique(EVs[EVs > 0]):                       # pairs of middles sharing a vertex
                mem = np.flatnonzero((EVs == v).any(axis=1))
                if mem.size >= 2:
                    a, b = np.triu_indices(mem.size, 1)
                    I.append(mem[a])
                    J.append(mem[b])
            if I:
                pk = np.unique(np.concatenate(I) * s.size + np.concatenate(J))
                I, J = s[pk // s.size], s[pk % s.size]
                inter = R[mids[I]] & R[mids[J]]
                pos = np.log2((inter & (~inter + _ONE)).astype(np.float64)).astype(np.int64)
                base = zm[I] + zm[J] - zsorted[pos] - zf
                dv = order[pos] + 1
                keep = base - minA[I] - minA[J] > tol
                I, J, base, dv = I[keep], J[keep], base[keep], dv[keep]
                cls = np.arange(1, C)
                cand = []
                for st in range(0, I.size, chunk):
                    i, j, bs = I[st:st + chunk], J[st:st + chunk], base[st:st + chunk]
                    li, lj = Lid[i][:, 1:], Lid[j][:, 1:]                # (B, C-1, 3), classes 1..C-1
                    V = -(Lc[i][:, 1:][:, :, :, None, None] + Lc[j][:, 1:][:, None, None, :, :])
                    union = (code_m[i] | code_m[j])[:, None, None] | cls[None, :, None] | cls[None, None, :]
                    pen = np.where(pc[union] < 2, np.inf, pen_of[union])  # (B, C-1, C-1)
                    V += (bs[:, None, None] - pen)[:, :, None, :, None]
                    bad = ((li == mids[j][:, None, None])[:, :, :, None, None]
                           | (lj == mids[i][:, None, None])[:, None, None, :, :]
                           | (li[:, :, :, None, None] == lj[:, None, None, :, :]))
                    V[bad] = -np.inf
                    for idx in self._top_entries(V, tol, top):
                        cand.append((float(V.ravel()[idx]), st, np.unravel_index(int(idx), V.shape)))
                cand.sort(key=lambda t: -t[0])
                for val, st, (b, s1, r1, s2, r2) in cand[:top]:
                    m1, m2 = I[st + b], J[st + b]
                    l1, l2 = Lid[m1, s1 + 1, r1], Lid[m2, s2 + 1, r2]
                    F = tuple(sorted(int(x) for x in (l1, mids[m1], mids[m2], l2)))
                    reps = tuple(sorted(int(x) for x in (Lb[m1, s1 + 1, r1], dv[st + b], Lb[m2, s2 + 1, r2])))
                    out.append((F, val, reps))
        return out

    # --- main routine
    def separate(self, zv_val, ze_val, lengths=(2, 3), max_per_f=3, skip=None, max_F=2):
        """
        Exact separation over the length-2 and length-3 families (see module docstring);
        with max_F=3 also over the |F| = 3 family (see _separate_F3), with max_F=4 also over
        |F| = 4 (see _separate_F4).
        zv_val: array (n+1,) with zv_val[v] for v = 1..n;  ze_val: array (m,).
        Returns violated cuts sorted by decreasing violation, at most max_per_f per f (the most
        violated one for each f is always included). Each cut is a dict
        {f, F (tuple), reps (tuple of vertices), U (tuple), viol, key}.
        """
        inst, tol, n = self.inst, self.tol, self.inst.n
        M, EV = self.masks, self.edge_verts
        zv = np.asarray(zv_val, dtype=np.float64)
        ze = np.asarray(ze_val, dtype=np.float64)
        zb = np.full(n + 1, np.inf)
        zb[1:] = zv[1:]
        skip = skip or set()
        found = []
        rank_info = None
        if max_F >= 4:          # vertex masks re-indexed by increasing zbar: lowest set bit = argmin
            order = np.argsort(zv[1:], kind="stable")
            rk = np.empty(n, dtype=np.int64)
            rk[order] = np.arange(n)
            R = np.zeros_like(M)
            for v in range(n):
                R |= ((M >> np.uint64(v)) & _ONE) << np.uint64(rk[v])
            rank_info = (R, zv[1:][order], order)
        for f in np.flatnonzero(ze < 1.0 - tol):
            zf = ze[f]
            fv = inst.edges[f]
            k = len(fv)
            nb = np.concatenate([self.incident[v] for v in fv])
            nb = nb[ze[nb] > zf + tol]
            if nb.size == 0:
                continue
            nb = np.unique(nb)
            nb = nb[nb != f]
            if nb.size == 0:
                continue
            if self.max_neighbors is not None and nb.size > self.max_neighbors:
                keep = np.argpartition(-ze[nb], self.max_neighbors - 1)[: self.max_neighbors]
                nb = nb[keep]
            # class of each neighbour: S = e ∩ f encoded on the k vertices of f
            Mnb = M[nb]
            code = np.zeros(nb.size, dtype=np.int64)
            for j, v in enumerate(fv):
                code |= ((Mnb >> np.uint64(v - 1)) & _ONE).astype(np.int64) << j
            full = (1 << k) - 1
            w = np.array([1.0 - zv[v] for v in fv])
            pen_of = np.array([w[[j for j in range(k) if not (u >> j) & 1]].sum() for u in range(1 << k)])
            zn = ze[nb]
            local = {}

            # ---- length 2: F = {e}, |f ∩ e| >= 2
            if 2 in lengths:
                two = (code & (code - 1)) != 0
                if two.any():
                    viol = zn[two] - zf - pen_of[code[two]]
                    for j in np.flatnonzero(viol > tol):
                        e = int(nb[two][j])
                        local[(e,)] = (float(viol[j]), ())

            # ---- length 3: best two edges per (b, class), then combine classes
            if 3 in lengths and nb.size >= 2:
                verts = EV[nb]                                     # (|nb|, kmax), -1 padded
                rows = np.repeat(np.arange(nb.size), verts.shape[1])
                bv = verts.ravel()
                ok = bv > 0
                rows, bv = rows[ok], bv[ok]
                key = bv * (1 << k) + code[rows]
                val = zn[rows]
                o = np.lexsort((-val, key))
                key_s, val_s, row_s = key[o], val[o], rows[o]
                first = np.flatnonzero(np.r_[True, key_s[1:] != key_s[:-1]])
                size = (n + 1) * (1 << k)
                T1 = np.full(size, -np.inf); E1 = np.full(size, -1, dtype=np.int64)
                T2 = np.full(size, -np.inf); E2 = np.full(size, -1, dtype=np.int64)
                T1[key_s[first]] = val_s[first]; E1[key_s[first]] = row_s[first]
                sec = first + 1
                has2 = sec < key_s.size
                has2[has2] = key_s[sec[has2]] == key_s[first[has2]]
                T2[key_s[first[has2]]] = val_s[sec[has2]]; E2[key_s[first[has2]]] = row_s[sec[has2]]
                T1 = T1.reshape(n + 1, -1); E1 = E1.reshape(n + 1, -1)
                T2 = T2.reshape(n + 1, -1); E2 = E2.reshape(n + 1, -1)
                c1, c2 = self._class_pairs(k)
                same = c1 == c2
                V = T1[:, c1] + np.where(same, T2[:, c1], T1[:, c2])
                V = V - zb[:, None] - zf - pen_of[c1 | c2][None, :]
                bs, ps = np.nonzero(V > tol)
                self.stats["f2_evaluated"] += int(np.isfinite(V).sum())
                self.stats["f2_violated"] += int(bs.size)
                for b, p in zip(bs, ps):
                    r1 = E1[b, c1[p]]
                    r2 = E2[b, c1[p]] if same[p] else E1[b, c2[p]]
                    F = tuple(sorted((int(nb[r1]), int(nb[r2]))))
                    v = float(V[b, p])
                    if F not in local or local[F][0] < v:
                        local[F] = (v, (int(b),))

            # ---- |F| = 3: middle m with two leaves (see _separate_F3)
            if max_F >= 3 and nb.size >= 2:
                for F, v, reps in self._separate_F3(f, zf, fv, nb, code, zn, pen_of, ze, zb):
                    if F not in local or local[F][0] < v:
                        local[F] = (v, reps)

            # ---- |F| = 4: stars and paths (see _separate_F4)
            if max_F >= 4 and nb.size >= 2:
                for F, v, reps in self._separate_F4(f, zf, fv, nb, code, zn, pen_of, ze, zb, rank_info):
                    if F not in local or local[F][0] < v:
                        local[F] = (v, reps)
            if not local:
                continue
            taken = 0
            for F, (viol, reps) in sorted(local.items(), key=lambda t: -t[1][0]):
                key = (int(f), frozenset(F), reps)
                if key in skip:
                    continue
                Uf = self.edge_sets[f].difference(*[self.edge_sets[e] for e in F])
                found.append(dict(f=int(f), F=F, reps=reps, U=tuple(sorted(Uf)), viol=viol, key=key))
                taken += 1
                if taken >= max_per_f:
                    break
        found.sort(key=lambda c: -c["viol"])
        return found

    def separate_reference(self, zv_val, ze_val, lengths=(2, 3), max_per_f=3, skip=None):
        """
        Slow reference implementation (enumerates all pairs e1, e2 per f); used only to test
        that separate() finds the same maximum violation.
        """
        inst, tol = self.inst, self.tol
        n = inst.n
        M = self.masks
        zv0 = np.asarray(zv_val[1:], dtype=np.float64)
        ze = np.asarray(ze_val, dtype=np.float64)

        # vertices re-indexed by increasing zbar: the lowest set bit of a remapped
        # intersection mask gives argmin_{v in e∩e'} zbar_v
        order = np.argsort(zv0, kind="stable")
        rank = np.empty(n, dtype=np.int64)
        rank[order] = np.arange(n)
        R = np.zeros_like(M)
        for v in range(n):
            R |= ((M >> np.uint64(v)) & _ONE) << np.uint64(rank[v])
        zsorted = zv0[order]

        skip = skip or set()
        found = []
        # only f with some room: need zbar_e > zbar_f for e in F, and zbar_e <= 1
        f_candidates = np.flatnonzero(ze < 1.0 - tol)
        for f in f_candidates:
            zf = ze[f]
            fv = self.inst.edges[f]
            Mf = M[f]
            nb = np.concatenate([self.incident[v] for v in fv])
            nb = nb[ze[nb] > zf + tol]
            if nb.size == 0:
                continue
            nb = np.unique(nb)
            nb = nb[nb != f]
            if nb.size == 0:
                continue
            if self.max_neighbors is not None and nb.size > self.max_neighbors:
                keep = np.argpartition(-ze[nb], self.max_neighbors - 1)[: self.max_neighbors]
                nb = nb[keep]
            pen_w = [(np.uint64(v - 1), 1.0 - zv0[v - 1]) for v in fv]

            def penalty(U):
                p = np.zeros(U.shape, dtype=np.float64)
                for sh, w in pen_w:
                    p += ((U >> sh) & _ONE).astype(np.float64) * w
                return p

            local = []
            # ---- length 2: F = {e}, |f ∩ e| >= 2
            if 2 in lengths:
                inter = M[nb] & Mf
                two = (inter & (inter - _ONE)) != 0
                if two.any():
                    e2 = nb[two]
                    U = Mf & ~M[e2]
                    viol = ze[e2] - zf - penalty(U)
                    for j in np.flatnonzero(viol > tol):
                        local.append((float(viol[j]), (int(e2[j]),), ()))
            # ---- length 3: F = {e1, e2}, e1 ∩ e2 != ∅
            if 3 in lengths and nb.size >= 2:
                i1, i2 = np.triu_indices(nb.size, 1)
                a, b = nb[i1], nb[i2]
                interR = R[a] & R[b]
                ok = interR != 0
                if ok.any():
                    a, b, interR = a[ok], b[ok], interR[ok]
                    U = Mf & ~(M[a] | M[b])
                    w = zsorted[self._ctz(interR)]
                    viol = ze[a] + ze[b] - w - zf - penalty(U)
                    sel = np.flatnonzero(viol > tol)
                    if sel.size:
                        reps = order[self._ctz(interR[sel])] + 1     # back to vertex labels
                        for j, rv in zip(sel, reps):
                            local.append((float(viol[j]), (int(a[j]), int(b[j])), (int(rv),)))
            if not local:
                continue
            local.sort(key=lambda t: -t[0])
            taken = 0
            for viol, F, reps in local:
                key = (int(f), frozenset(F), reps)
                if key in skip:
                    continue
                if not self._has_berge_cycle_through_f(int(f), F):
                    continue
                Uf = self.edge_sets[f].difference(*[self.edge_sets[e] for e in F])
                found.append(dict(f=int(f), F=F, reps=reps, U=tuple(sorted(Uf)), viol=viol, key=key))
                taken += 1
                if taken >= max_per_f:
                    break
        found.sort(key=lambda c: -c["viol"])
        return found


# ----------------------------------------------------------------------------- cutting loop

def root_cutting_loop(inst, threads=None, lengths=(2, 3), max_rounds=50, max_cuts_per_round=None,
                      max_per_f=3, time_limit=600.0, stall_rounds=3, stall_tol=1e-4,
                      max_neighbors=None, tol=1e-5, verbose=False, return_point=False,
                      max_F=2, max_middles=None, return_all_cuts=False, family="st", staged=True,
                      private_leaves=False):
    """
    Solve the LP of the standard linearization, then repeatedly add the most violated cuts of the
    chosen family: 'st' (spanning-tree inequalities with |F| <= max_F), 'flower' or 'ri' (running
    intersection inequalities, see ri_separation.py), 'ob' (odd beta-cycle inequalities with E^- = {f}
    and |F| = 2, see ob_separation.py), or a tuple of them, e.g. ('ri', 'st'), for the
    union of the families (each round uses the first separator, in this order, that finds a cut).
    Stops when no cut is violated, after max_rounds, when time_limit (s) is exceeded, or when the
    bound improved by less than stall_tol * max(1, |gap so far|) over the last stall_rounds rounds.
    staged=True (ST with max_F >= 3): each round first runs the |F| <= 2 separator and runs the larger
    ones only if it finds nothing; 'no_violated_cut' is still reached only when the full |F| <= max_F
    separator finds nothing, so the final bound is the same as without staging.
    max_cuts_per_round=None means max(2000, m // 10).
    private_leaves: leaf rule of the ST separator (see STSeparator.__init__); False = published setting.
    Only cuts with a nonzero dual at the final LP are returned (the final LP value is unchanged).
    The returned dict also has 'sep_stats' (candidate counts of the ST separator, see STSeparator).
    """
    t_start = time.perf_counter()
    if max_cuts_per_round is None:
        max_cuts_per_round = max(2000, inst.m // 10)
    model, zv, ze = build_standard_linearization(inst, binary=False, threads=threads)
    model.setParam("Method", 1)               # dual simplex: warm starts after adding cuts
    model.optimize()
    assert model.Status == GRB.OPTIMAL, f"LP status {model.Status}"
    lp_sl = model.ObjVal
    stages = []
    st_seps = []
    for fam in ([family] if isinstance(family, str) else list(family)):   # e.g. ("ri", "st"): union
        if fam == "st":
            sep = STSeparator(inst, max_neighbors=max_neighbors, tol=tol, max_middles=max_middles,
                              private_leaves=private_leaves)
            st_seps.append(sep)
            levels = list(range(2, max_F + 1)) if staged else [max_F]
            stages += [lambda zv_, ze_, skip, sep=sep, mf=mf: sep.separate(
                zv_, ze_, lengths=lengths, max_per_f=max_per_f, skip=skip, max_F=mf) for mf in levels]
        elif fam in ("flower", "ri"):
            import ri_separation
            rsep = ri_separation.RISeparator(inst, flower=(fam == "flower"), tol=tol)
            stages.append(lambda zv_, ze_, skip, rsep=rsep: rsep.separate(zv_, ze_, max_per_f=max_per_f,
                                                                          skip=skip))
        elif fam == "ob":                      # odd beta-cycle ineqs, E^- = {f}, |F| = 2 (ob_separation.py)
            import ob_separation
            osep = ob_separation.OBSeparator(inst, tol=tol)
            stages.append(lambda zv_, ze_, skip, osep=osep: osep.separate(zv_, ze_, max_per_f=max_per_f,
                                                                          skip=skip))
        else:
            raise ValueError(f"unknown family {fam!r}")

    added = {}                                 # key -> (cut, constr)
    history = [dict(round=0, bound=lp_sl, added=0, sep_time=0.0, lp_time=model.Runtime,
                    max_viol=None, stage=None)]
    stop_reason = "max_rounds"
    for rnd in range(1, max_rounds + 1):
        if time.perf_counter() - t_start > time_limit:
            stop_reason = "time_limit"
            break
        zv_val = np.zeros(inst.n + 1)
        for v, var in zv.items():
            zv_val[v] = var.X
        ze_val = np.array(model.getAttr("X", ze))
        ts = time.perf_counter()
        for stage, separate in enumerate(stages):
            cuts = separate(zv_val, ze_val, added.keys())
            if cuts:
                break
        sep_time = time.perf_counter() - ts
        if not cuts:
            stop_reason = "no_violated_cut"
            history.append(dict(round=rnd, bound=model.ObjVal, added=0, sep_time=sep_time,
                                lp_time=0.0, max_viol=None, stage=None))
            break
        cuts = cuts[:max_cuts_per_round]
        for c in cuts:
            lhs, rhs = cut_expression(c, zv, ze)
            added[c["key"]] = (c, model.addConstr(lhs <= rhs))
        model.optimize()
        assert model.Status == GRB.OPTIMAL, f"LP status {model.Status}"
        history.append(dict(round=rnd, bound=model.ObjVal, added=len(cuts), sep_time=sep_time,
                            lp_time=model.Runtime, max_viol=cuts[0]["viol"], stage=stage))
        if verbose:
            print(f"  round {rnd:3d}: bound {model.ObjVal:.4f}  +{len(cuts)} cuts "
                  f"(max viol {cuts[0]['viol']:.3f})  sep {sep_time:.2f}s  lp {model.Runtime:.2f}s")
        if rnd >= stall_rounds:
            gain = model.ObjVal - history[-1 - stall_rounds]["bound"]
            if gain < stall_tol * max(1.0, abs(model.ObjVal - lp_sl)):
                stop_reason = "stall"
                break

    lp_st = model.ObjVal
    # Keep only cuts with a nonzero dual multiplier at the final LP: the optimal dual solution
    # stays feasible for the reduced system, so its LP value is still exactly lp_st.
    final_cuts = []
    for c, con in added.values():
        if abs(con.Pi) > 1e-9:
            c["dual"] = abs(con.Pi)            # used to rank cuts by their contribution to the bound
            final_cuts.append(c)
    final_cuts.sort(key=lambda c: -c["dual"])
    point = None
    if return_point:                           # final LP point (for verification only)
        zv_final = np.zeros(inst.n + 1)
        for v, var in zv.items():
            zv_final[v] = var.X
        point = (zv_final, np.array(model.getAttr("X", ze)))
    loop_time = time.perf_counter() - t_start
    model.dispose()
    out = dict(family=family if isinstance(family, str) else "+".join(family), lp_sl=lp_sl, lp_st=lp_st,
               rounds=len(history) - 1, stop_reason=stop_reason, cuts_generated=len(added), cuts=final_cuts, loop_time=loop_time,
               sep_time=sum(h["sep_time"] for h in history), history=history,
               sep_stats={k: sum(s.stats[k] for s in st_seps) for k in st_seps[0].stats} if st_seps else None)
    if return_point:
        out["point"] = point
    if return_all_cuts:                        # every cut added in any round (for verification only)
        out["all_cuts"] = [c for c, _ in added.values()]
    return out


# ----------------------------------------------------------------------------- MIP

def solve_mip(inst, cuts=(), time_limit=3600.0, threads=None, seed=0, log_file=None, mip_focus=None,
              cut_mode="constraint"):
    """
    Solve the standard-linearization MILP (plus the given ST cuts) with Gurobi.
    cut_mode='constraint': cuts are ordinary model constraints;
    cut_mode='user': cuts are passed as user cuts (constraint attribute Lazy = -1), which Gurobi
    keeps in a cut pool and only adds to node LPs when useful.
    """
    model, zv, ze = build_standard_linearization(inst, binary=True, threads=threads,
                                                 output=log_file is not None)
    if log_file is not None:
        model.setParam("LogFile", log_file)
        model.setParam("LogToConsole", 0)
    assert cut_mode in ("constraint", "user")
    for c in cuts:
        lhs, rhs = cut_expression(c, zv, ze)
        con = model.addConstr(lhs <= rhs)
        if cut_mode == "user":
            con.Lazy = -1
    model.setParam("TimeLimit", max(1.0, time_limit))
    model.setParam("Seed", seed)
    # integral objective at integer points: an absolute gap < 1 proves optimality
    model.setParam("MIPGap", 0.0)
    model.setParam("MIPGapAbs", 0.999)
    if mip_focus is not None:
        model.setParam("MIPFocus", mip_focus)
    model.optimize()
    res = dict(status={GRB.OPTIMAL: "optimal", GRB.TIME_LIMIT: "time_limit"}.get(model.Status, str(model.Status)),
               runtime=model.Runtime, nodes=model.NodeCount, n_cuts=len(cuts), cut_mode=cut_mode)
    res["primal"] = model.ObjVal if model.SolCount > 0 else None
    res["dual"] = model.ObjBound
    res["gap"] = model.MIPGap if model.SolCount > 0 else None
    try:
        res["max_mem_gb"] = model.MaxMemUsed
    except (AttributeError, gp.GurobiError):
        res["max_mem_gb"] = None
    model.dispose()
    return res


# ----------------------------------------------------------------------------- validation

def verify_cuts_bruteforce(inst, cuts, chunk=1 << 16):
    """
    Check every cut on all 2^n binary points (n <= 24). Returns (n_violated_cuts, n_tight_cuts).
    A cut is 'tight' if some binary point satisfies it with equality.
    """
    n = inst.n
    assert n <= 24, "brute force only for small n"
    masks = [sum(1 << (v - 1) for v in e) for e in inst.edges]
    worst = np.full(len(cuts), -np.inf)
    for start in range(0, 1 << n, chunk):
        X = np.arange(start, min(start + chunk, 1 << n), dtype=np.int64)
        for k, c in enumerate(cuts):
            lhs = np.zeros(X.shape, dtype=np.int64)
            for e in c["F"]:
                lhs += (X & masks[e]) == masks[e]
            lhs -= (X & masks[c["f"]]) == masks[c["f"]]
            for v in c["reps"]:
                lhs -= (X >> (v - 1)) & 1
            for v in c["U"]:
                lhs += (X >> (v - 1)) & 1
            worst[k] = max(worst[k], lhs.max() - cut_rhs(c))
    return int((worst > 0).sum()), int((worst == 0).sum())
