"""Exhaustive enumeration of spanning-tree inequalities on small hypergraphs, with facet tests.

Shared by facets_small_examples.py and facets_gamma_random.py.

A hypergraph is a pair (V, E): V is a list of vertex labels (integers) and E a dict mapping a
hyperedge name to its set of vertices, e.g. E = {"e156": {1, 5, 6}, ...}. The variables of P_G
are ordered as the vertices of V, then the hyperedges of E in dict order. An inequality a.z <= b
is stored as the tuple (a_1, ..., a_n, b) of integers.

Notation as in the article: a triple (f, F, T) with representatives, U_f = uncovered vertices of
f, C_f = covered vertices; the facet tests enumerate the 2^|V| binary points of P_G, so they are
exact but only meant for hypergraphs with at most about 10 vertices.
"""
import itertools
import os
import re
import subprocess
import tempfile
from collections import Counter

import numpy as np

XPORTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "xporta.exe")


# ---------------------------------------------------------------- polytope and facets
def binary_points(V, E):
    """All 2^|V| binary points of P_G, one per row, columns ordered as V then E.

    A binary point is fixed by the set S of vertices with value 1; z_e = 1 iff e is a subset of S.
    Example: V = [1, 2], E = {"e12": {1, 2}} -> rows (0,0,0), (0,1,0), (1,0,0), (1,1,1).
      V, E    : the hypergraph (see the module docstring)
      returns : integer array of shape (2^|V|, |V| + |E|)
    """
    pts = []
    for bits in itertools.product([0, 1], repeat=len(V)):
        S = {v for v, b in zip(V, bits) if b}
        pts.append(list(bits) + [int(e <= S) for e in E.values()])
    return np.array(pts, dtype=int)


def is_facet(P, a, b):
    """True iff a.z <= b is valid on the points P and defines a facet of their convex hull.

    P_G is full-dimensional, so the test is: the points with a.z = b contain dim = P.shape[1]
    affinely independent points, i.e. the matrix with rows (p, 1), p tight, has rank P.shape[1].
    Example: on the 4 points of the binary_points example, z_v1 <= 1 is tight at (1,0,0) and
    (1,1,1) only: rank 2 < 3, so it is not a facet.
      P : array of points (rows), a : integer coefficient vector, b : right-hand side
      raises ValueError if the inequality is not valid on P
    """
    lhs = P @ np.asarray(a)
    if lhs.max() > b:
        raise ValueError("inequality not valid")
    tight = P[lhs == b]
    if len(tight) < P.shape[1]:
        return False
    M = np.hstack([tight, np.ones((len(tight), 1), dtype=int)])
    return int(np.linalg.matrix_rank(M)) == P.shape[1]


def porta_facets(P):
    """All facets of the convex hull of the points P, computed with PORTA (xporta -T).

    PORTA runs in a temporary folder, so no file is left behind. P_G is full-dimensional, so the
    output contains only inequalities '<='.
    Example: for the 4 points of the binary_points example the result has the 4 facets of the
    standard linearization of one edge, e.g. (0, 0, -1, 0) for -z_e12 <= 0.
      P       : array of 0/1 points (rows)
      returns : set of tuples (a_1, ..., a_n, b), coefficients normalized by PORTA (integers)
    """
    term = re.compile(r"([+-])(\d*)x(\d+)")
    out = set()
    with tempfile.TemporaryDirectory() as tmp:
        poi = os.path.join(tmp, "points.poi")
        with open(poi, "w") as fh:
            fh.write(f"DIM = {P.shape[1]}\n\nCONV_SECTION\n")
            for row in P:
                fh.write(" ".join(map(str, row)) + "\n")
            fh.write("END\n")
        subprocess.run([XPORTA, "-T", poi], cwd=tmp, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with open(poi + ".ieq") as fh:
            for line in fh:
                m = re.match(r"\s*\(\s*\d+\)\s*(.*?)\s*(<=|>=|==)\s*([+-]?\d+)\s*$", line)
                if not m:
                    continue
                body, sense, rhs = m.groups()
                if sense != "<=":
                    raise ValueError(f"unexpected PORTA row: {line}")
                body = body.replace(" ", "")
                if body[0] not in "+-":
                    body = "+" + body
                a = [0] * P.shape[1]
                for sgn, num, var in term.findall(body):
                    a[int(var) - 1] = (1 if sgn == "+" else -1) * (int(num) if num else 1)
                out.add(tuple(a) + (int(rhs),))
    return out


# ---------------------------------------------------------------- spanning-tree inequalities
def spanning_trees(F, E):
    """All spanning trees of the intersection graph I(F) of the hyperedges named in F.

    Each tree is a tuple of edges (a, b), a < b; a single hyperedge gives one empty tree, and a
    disconnected I(F) gives no tree.
    Example (Example 1 of the article): F = ("e247", "e456", "e156"): e247 & e156 is empty, so the
    only tree is (("e247", "e456"), ("e156", "e456")).
      F : iterable of hyperedge names, E : the hyperedges
    """
    nodes = sorted(F)
    edges = [(a, b) for a, b in itertools.combinations(nodes, 2) if E[a] & E[b]]
    trees = []
    for sub in itertools.combinations(edges, len(nodes) - 1):
        parent = {x: x for x in nodes}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        ok = True
        for a, b in sub:
            ra, rb = find(a), find(b)
            if ra == rb:
                ok = False
                break
            parent[ra] = rb
        if ok:
            trees.append(sub)
    return trees


def trees_with_reps(F, E):
    """All pairs (T, reps): T a spanning tree of I(F), reps[i] a vertex of the i-th edge of T.

    Example (Example 1): F = ("e247", "e456", "e156") -> the tree above with reps (4, 5) or
    (4, 6), since e247 & e456 = {v4} and e456 & e156 = {v5, v6}.
    """
    out = []
    for T in spanning_trees(F, E):
        for reps in itertools.product(*[sorted(E[a] & E[b]) for a, b in T]):
            out.append((T, reps))
    return out


def st_inequality(V, E, f, F, reps):
    """The spanning-tree inequality of (f, F, T), as a tuple (a_1, ..., a_n, b).

    Only the multiset of representatives matters, not the tree itself:
      sum_{e in F} z_e - sum_{reps} z_v - z_f + sum_{v in U_f} z_v <= |U_f|.
    Example (Example 1): f = "e1278", F = ("e247","e456","e156"), reps = (4, 6) ->
      z_e247 + z_e456 + z_e156 - z_v4 - z_v6 - z_e1278 + z_v8 <= 1.
    """
    names = list(E)
    a = [0] * (len(V) + len(E))
    U = E[f] - set().union(*(E[e] for e in F))
    for e in F:
        a[len(V) + names.index(e)] += 1
    for v in reps:
        a[V.index(v)] -= 1
    a[len(V) + names.index(f)] -= 1
    for v in U:
        a[V.index(v)] += 1
    return tuple(a) + (len(U),)


def enumerate_triples(V, E, max_F=None):
    """Yield every (f, F, T, reps) that satisfies the assumptions of the definition.

    That is: f in E, F a nonempty subset of E - {f} with |F| <= max_F (no bound if None),
    I(F) connected, |C_f| >= 2, T a spanning tree of I(F) and every choice of representatives.
    Example: Example 1 hypergraph, max_F = None -> 267 triples, 138 distinct inequalities.
    """
    for f in E:
        others = [e for e in E if e != f]
        kmax = len(others) if max_F is None else min(max_F, len(others))
        for k in range(1, kmax + 1):
            for F in itertools.combinations(others, k):
                if len(E[f] & set().union(*(E[e] for e in F))) < 2:
                    continue
                for T, reps in trees_with_reps(F, E):
                    yield f, F, T, reps


def format_inequality(vec, V, E):
    """Readable form of (a_1, ..., a_n, b) with variable names v1, ..., e156, ...

    Example: (0,0,0,-1, 0,-1,0,1, -1,1,0,0,1,1, 1) on Example 1 ->
      '-v4 -v6 +v8 -e1278 +e247 +e456 +e156 <= 1'
    """
    names = [f"v{v}" for v in V] + list(E)
    terms = [f"{'+' if c > 0 else '-'}{'' if abs(c) == 1 else abs(c)}{names[i]}"
             for i, c in enumerate(vec[:-1]) if c]
    return " ".join(terms) + f" <= {vec[-1]}"


# ---------------------------------------------------------------- Corollary cor:facet-necessary
def violates_N1(E, f, F, T):
    """(N1) fails: |F| >= 2 and some leaf of T has no private vertex.

    A private vertex of a leaf l is a vertex of l & f that lies in no other hyperedge of F.
    Example (Figure delta (b) of the article): the leaf e569 has an empty trace on
    f = e1278, hence no private vertex -> True.
    """
    if len(F) < 2:
        return False
    deg = Counter(x for edge in T for x in edge)
    for leaf in (x for x in F if deg[x] == 1):
        others = set().union(*(E[e] for e in F if e != leaf))
        if not ((E[leaf] & E[f]) - others):
            return True
    return False


def violates_N2(E, f, F):
    """(N2) fails: some g outside F + {f}, h in F and w in g & h with g - {w} inside U_f(F).

    Example (Figure epsilon (a)): g = e378, h = e346, w = v3, g - {w} = {v7, v8} = U_f -> True.
    """
    U = E[f] - set().union(*(E[e] for e in F))
    for g in E:
        if g == f or g in F:
            continue
        for h in F:
            for w in E[g] & E[h]:
                if (E[g] - {w}) <= U:
                    return True
    return False


def is_delta_extension(E, f, F, reps, cache=None):
    """True iff (f, F, T) is a delta-extension of some other triple (f, F0, T0).

    Definition def:delta_extension: F0 strictly inside F, I(F0) connected, U_f(F0) = U_f(F)
    (hence |C_f(F0)| >= 2), and a tree T0 of I(F0) with representatives R0 such that the
    representatives of T are R0 plus one vertex w_g in g for every g in F - F0 (multisets).
    Example (Example 1, larger family, reps (4,3,5,6)): F0 = {e247,e456,e156} with R0 = (4,6);
    the leftover v3, v5 go to e34 (v3 in e34) and e35 (v5 in e35) -> True.
      cache : optional dict reused across calls (key: frozenset F0 -> list of Counters R0)
    """
    if cache is None:
        cache = {}
    U = E[f] - set().union(*(E[e] for e in F))
    R = Counter(reps)
    for k in range(1, len(F)):
        for F0 in itertools.combinations(sorted(F), k):
            if E[f] - set().union(*(E[e] for e in F0)) != U:
                continue
            key = frozenset(F0)
            if key not in cache:
                cache[key] = [Counter(r) for _, r in trees_with_reps(F0, E)]
            new = [g for g in F if g not in F0]
            for R0 in cache[key]:
                if R0 - R:                       # R0 is not contained in R
                    continue
                left = list((R - R0).elements())
                if any(all(w in E[g] for w, g in zip(perm, new))
                       for perm in set(itertools.permutations(left))):
                    return True
    return False


# ---------------------------------------------------------------- gamma-cycles
def is_gamma_cycle_order(seq, E):
    """True iff the cyclic order seq = (e_1, ..., e_m), m >= 3, carries a gamma-cycle.

    Gamma-cycle v_1, e_1, v_2, ..., v_m, e_m, v_1 (Definition def:cycles): e_m & e_1 is nonempty
    (v_1 may lie in other hyperedges of the cycle) and, for i = 2..m, e_{i-1} & e_i has a vertex
    in no other hyperedge of seq. The vertices are then automatically distinct.
    Example (Proposition non-containment (ii)): seq = (e156, e456, e34, e35): v1 = v5 in
    e35 & e156; v6, v4, v3 lie in exactly two consecutive hyperedges -> True.
    """
    m = len(seq)
    if m < 3 or not (E[seq[-1]] & E[seq[0]]):
        return False
    for i in range(1, m):
        a, b = seq[i - 1], seq[i]
        others = set().union(*(E[x] for x in seq if x != a and x != b))
        if not ((E[a] & E[b]) - others):
            return False
    return True


def gamma_labels(f, F, E):
    """Gamma-cycles through f in the partial hypergraph with hyperedges F + {f}.

    Returns (contains, uses_all):
      contains : some gamma-cycle through f uses a subset of F + {f}  (f in it, >= 3 hyperedges)
      uses_all : some gamma-cycle through f uses all the hyperedges of F + {f}
    Every ordering is tried (all rotations and both directions). |F| = 1 gives (False, False).
    Example (Example 1): f = e1278, F = {e247,e34,e35,e456,e156} -> (True, False): the
    beta-cycle on f, e247, e456, e156 lies in H, but no gamma-cycle uses all six hyperedges.
    """
    contains = uses_all = False
    for k in range(len(F), 1, -1):               # largest subsets first
        for sub in itertools.combinations(F, k):
            if any(is_gamma_cycle_order(p, E) for p in itertools.permutations((f,) + sub)):
                contains = True
                if k == len(F):
                    uses_all = True
                return contains, uses_all
    return contains, uses_all
