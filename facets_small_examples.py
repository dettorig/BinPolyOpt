"""Facets of spanning-tree inequalities on the small hypergraphs of the article (Section 4).

1. The spanning-tree inequality of Example 1 (f = e1278, F = {e247, e456, e156}) defines a facet
   of P_G, for both choices v6 and v5 of the representative of the edge {e456, e156}.
2. On the hypergraph of Example 1, and on those of the figures of Section 4, all the
   spanning-tree inequalities are enumerated (every f, F, T and choice of representatives) and
   classified: facet or not, and, for the non-facets, which conditions of Corollary
   cor:facet-necessary exclude them ((N1), (N2), delta-extension). An inequality is excluded when
   SOME triple giving it violates a condition. The non-facets that no condition excludes are
   written as the sum of two facet-defining spanning-tree inequalities.

Every facet test is done twice: rank of the tight binary points, and the facet list of PORTA.

Usage:   python facets_small_examples.py
Output:  facet_results/small_examples.json (and a summary on screen). Runs in about a minute.
"""
import json
import os

import numpy as np

from st_enumeration import (binary_points, is_facet, porta_facets, enumerate_triples,
                            st_inequality, format_inequality, violates_N1, violates_N2,
                            is_delta_extension)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "facet_results", "small_examples.json")

# Example 1 (Figure fig:running-example), f = e1278
EXAMPLE1 = {"e1278": {1, 2, 7, 8}, "e247": {2, 4, 7}, "e34": {3, 4}, "e35": {3, 5},
            "e456": {4, 5, 6}, "e156": {1, 5, 6}}
HYPERGRAPHS = {
    "example1": ([1, 2, 3, 4, 5, 6, 7, 8], EXAMPLE1),
    # Figure fig:delta-extension-example: Example 1 plus v9 and e569
    "figure_delta": ([1, 2, 3, 4, 5, 6, 7, 8, 9], {**EXAMPLE1, "e569": {5, 6, 9}}),
    # Figure fig:epsilon-extension-example (b), and (a) without e378
    "figure_epsilon": ([1, 2, 3, 4, 5, 6, 7, 8],
                       {"e1278": {1, 2, 7, 8}, "e24": {2, 4}, "e35": {3, 5}, "e156": {1, 5, 6},
                        "e456": {4, 5, 6}, "e346": {3, 4, 6}, "e378": {3, 7, 8}}),
    "figure_epsilon_without_e378": ([1, 2, 3, 4, 5, 6, 7, 8],
                                    {"e1278": {1, 2, 7, 8}, "e24": {2, 4}, "e35": {3, 5},
                                     "e156": {1, 5, 6}, "e456": {4, 5, 6}, "e346": {3, 4, 6}}),
}


def check_example1():
    """Facet test (rank and PORTA) of the Example 1 inequality with representatives (v4, v6)
    and (v4, v5). Returns a list of dicts {"inequality", "facet_rank", "facet_porta", ...}.

    Example output entry: {"inequality": "-v4 -v6 +v8 -e1278 +e247 +e456 +e156 <= 1",
    "facet_rank": True, "facet_porta": True, "tight_points": 50, "dim": 14}.
    """
    V, E = HYPERGRAPHS["example1"]
    P = binary_points(V, E)
    facets = porta_facets(P)
    out = []
    for reps in [(4, 6), (4, 5)]:
        vec = st_inequality(V, E, "e1278", ("e247", "e456", "e156"), reps)
        a, b = np.array(vec[:-1]), vec[-1]
        out.append({"inequality": format_inequality(vec, V, E),
                    "facet_rank": is_facet(P, a, b), "facet_porta": vec in facets,
                    "tight_points": int(((P @ a) == b).sum()), "dim": P.shape[1]})
    return out


def classify(V, E):
    """Enumerate and classify all spanning-tree inequalities of (V, E); return a summary dict.

    Keys (counts of DISTINCT inequalities): inequalities, facets, nonfacets, excluded_N1,
    excluded_N2, excluded_delta, excluded_N2_only (by (N2) but not by (N1) or delta),
    not_excluded, plus triples (number of (f, F, T, reps)), the check facets_violating (must be
    0), and the list not_excluded_detail (inequality, its triples, two facet-defining
    spanning-tree inequalities that sum to it).
    Example: Example 1 -> inequalities 138, facets 18, nonfacets 120, excluded_N1 114,
    excluded_N2 3, not_excluded 6.
    """
    P = binary_points(V, E)
    facets = porta_facets(P)
    by_vec, cache, n_triples = {}, {}, 0
    for f, F, T, reps in enumerate_triples(V, E):
        n_triples += 1
        vec = st_inequality(V, E, f, F, reps)
        d = by_vec.setdefault(vec, {"triples": [], "N1": False, "N2": False, "delta": False})
        d["triples"].append([f, list(F), [list(e) for e in T], list(reps)])
        d["N1"] |= violates_N1(E, f, F, T)
        d["N2"] |= violates_N2(E, f, F)
        d["delta"] |= is_delta_extension(E, f, F, reps, cache)

    mismatch = 0
    for vec, d in by_vec.items():
        d["facet"] = vec in facets
        mismatch += d["facet"] != is_facet(P, np.array(vec[:-1]), vec[-1])
    if mismatch:
        raise RuntimeError(f"rank test and PORTA disagree on {mismatch} inequalities")

    fac = [v for v, d in by_vec.items() if d["facet"]]
    non = [d for d in by_vec.values() if not d["facet"]]
    detail = []
    for vec, d in by_vec.items():
        if d["facet"] or d["N1"] or d["N2"] or d["delta"]:
            continue
        pair = next(([format_inequality(x, V, E), format_inequality(y, V, E)]
                     for i, x in enumerate(fac) for y in fac[i:]
                     if tuple(np.add(x, y)) == vec), None)
        detail.append({"inequality": format_inequality(vec, V, E), "triples": d["triples"],
                       "sum_of_facets": pair})
    return {
        "vertices": len(V), "hyperedges": len(E), "facets_of_P_G": len(facets),
        "triples": n_triples, "inequalities": len(by_vec), "facets": len(fac),
        "nonfacets": len(non),
        "excluded_N1": sum(d["N1"] for d in non),
        "excluded_N2": sum(d["N2"] for d in non),
        "excluded_delta": sum(d["delta"] for d in non),
        "excluded_N2_only": sum(d["N2"] and not (d["N1"] or d["delta"]) for d in non),
        "not_excluded": len(detail),
        "facets_violating": sum(by_vec[v]["N1"] or by_vec[v]["N2"] or by_vec[v]["delta"]
                                for v in fac),
        "not_excluded_detail": detail,
    }


if __name__ == "__main__":
    res = {"example1_facet_check": check_example1(), "classification": {}}
    for row in res["example1_facet_check"]:
        print(f"{row['inequality']}: facet (rank) {row['facet_rank']}, facet (PORTA) "
              f"{row['facet_porta']}, {row['tight_points']} tight points, dim {row['dim']}")
    keys = ["inequalities", "facets", "nonfacets", "excluded_N1", "excluded_N2",
            "excluded_delta", "excluded_N2_only", "not_excluded", "facets_violating"]
    print("\n" + f"{'hypergraph':30s}" + "".join(f"{k:>17s}" for k in keys))
    for name, (V, E) in HYPERGRAPHS.items():
        s = classify(V, E)
        res["classification"][name] = s
        print(f"{name:30s}" + "".join(f"{s[k]:>17d}" for k in keys))
        missing = [x["inequality"] for x in s["not_excluded_detail"] if x["sum_of_facets"] is None]
        if missing:
            print("   not written as a sum of two facet-defining ST inequalities:", missing)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"\nwritten {OUT}")
