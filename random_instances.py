"""
Random BPO instances in the setting of Del Pia-Di Gregorio (Algorithmica 2023, Sect. 4), which follows
Crama-Rodriguez-Heck (Discrete Optim. 2017):
  - choose the number of nodes n = |V| and of edges m = |E|;
  - each edge cardinality c is drawn from {2, ..., r_max} with probability proportional to 2^(1-c)
    (the paper uses r_max = n; our separators need |e| <= 6, and P(c >= 7) = 2^-5 ~ 3%);
  - the nodes of an edge are drawn uniformly from V without repetition; parallel edges are rejected.
The paper does not need an objective (it only removes nest points); here every edge gets an integer
coefficient drawn uniformly from {-K, ..., K} \\ {0} (integer objective, so solve_mip's MIPGapAbs
0.999 still proves optimality). Optionally also linear terms with the same distribution.

Instances are deterministic in (n, m, rep, seed); the reference value is the optimum computed by
Gurobi (solve_reference), cached in a JSON file.
"""
import json
import os

import numpy as np

from bern_instances import Instance


def instance_name(n, m, rep):
    return f"rand{n}.{m}.{rep}"


def generate(n, m, rep=0, r_max=6, coef_range=100, linear=False, seed=0, edge_pos=0.5, lin_pos=0.5):
    """edge_pos / lin_pos: probability that an edge / linear coefficient is positive (0.5: symmetric)."""
    if r_max > n:
        r_max = n
    sizes = np.arange(2, r_max + 1)
    p = 2.0 ** (1 - sizes)
    p /= p.sum()
    rng = np.random.default_rng([seed, n, m, rep])
    edges, seen = [], set()
    max_edges = sum(int(np.prod(range(n - c + 1, n + 1)) // np.prod(range(1, c + 1))) for c in sizes)
    assert m <= max_edges, f"at most {max_edges} distinct edges with n={n}, r_max={r_max}"
    while len(edges) < m:
        c = int(rng.choice(sizes, p=p))
        e = tuple(sorted(int(v) for v in rng.choice(np.arange(1, n + 1), size=c, replace=False)))
        if e not in seen:                       # no parallel edges
            seen.add(e)
            edges.append(e)

    def coef(p_pos):
        k = int(rng.integers(1, coef_range + 1))
        return k if rng.random() < p_pos else -k

    cost = [coef(edge_pos) for _ in edges]
    lin = {v: coef(lin_pos) for v in range(1, n + 1)} if linear else {}
    inst = Instance(name=instance_name(n, m, rep), n=n, edges=edges, cost=cost, lin=lin)
    inst.ref = {}
    return inst


def solve_reference(inst, cache, time_limit=3600.0, threads=6):
    """Optimum of inst by Gurobi (standard linearization MILP), cached in the JSON file `cache`."""
    import st_separation as ss
    refs = json.load(open(cache, encoding="utf-8")) if os.path.exists(cache) else {}
    if inst.name not in refs:
        r = ss.solve_mip(inst, (), time_limit=time_limit, threads=threads)
        refs[inst.name] = dict(best_primal=r["primal"], best_dual=r["dual"],
                               proven_optimal=r["status"] == "optimal", runtime=r["runtime"])
        import gap_bernasconi
        gap_bernasconi.save_json(refs, cache)
    inst.ref = refs[inst.name]
    return inst.ref
