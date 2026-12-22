"""
Leaf rule of the ST separation (article, Section 5.1, third rule): the published setting requires every
leaf of T to meet f; the stronger rule requires every leaf to have a private vertex of f (a vertex of f in
no other hyperedge of F), option private_leaves of st_separation.STSeparator. Both are exact, so they give
the same bound; this script compares their cost in the exact cutting-plane loop of ST2 (|F| <= 2).

For each of the 50 instances of the main test set (same generator and sizes as solve_random.py), the loop
is run with the published rule and then with the stronger one, back to back so that the times are
comparable, with 5 threads as in the article. One JSON with all results, resumable.

  python leaf_rule_st2.py --low-priority          # about 25 minutes on the laptop of the article
  python leaf_rule_st2.py --summary-only          # print the numbers reported in Section 5.1

Output: rand_results/leaf_rule/leaf_rule_st2.json, {instance: {"ST2": {"weak": {...}, "strong": {...}}}},
where weak = published rule and strong = stronger rule, and each run has lp (final bound), stop, rounds,
cuts_added, cuts_active, loop_time, sep_time (seconds) and stats (candidates evaluated and violated by the
separator, see STSeparator).
"""
import argparse
import json
import math
import os
import statistics
import time

import random_instances as rg
import st_separation as ss

GEN = dict(r_max=6, coef_range=100, linear=True, seed=0)          # as in solve_random.py
SIZES = [(40, 1250), (40, 1500), (40, 1750), (60, 1250), (60, 1500)]
REPS = range(10)
RULES = (("weak", False), ("strong", True))                       # name, value of private_leaves
OUT = "rand_results/leaf_rule/leaf_rule_st2.json"


def set_low_priority():
    """Below-normal priority and all cores but one, as in solve_random.py --low-priority."""
    import psutil
    p = psutil.Process()
    p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    ncpu = psutil.cpu_count()
    if ncpu and ncpu > 2:
        p.cpu_affinity(list(range(ncpu - ncpu // psutil.cpu_count(logical=False))))


def run(out=OUT, threads=5):
    """
    Run the exact ST2 loop with both leaf rules on the 50 instances and save the results to `out`; runs
    already in `out` are skipped. Example: run() -> {'rand40.1250.0': {'ST2': {'weak': {...},
    'strong': {...}}}, ...}, where e.g. weak['lp'] = -6952.0586 is the bound of ST2 on rand40.1250.0.
      out      JSON file of the results
      threads  Gurobi threads (5 in the article)
    Returns the dictionary of results.
    """
    res = json.load(open(out, encoding="utf-8")) if os.path.exists(out) else {}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for rep in REPS:
        for n, m in SIZES:
            inst = rg.generate(n, m, rep, **GEN)
            for rule, flag in RULES:
                if res.get(inst.name, {}).get("ST2", {}).get(rule):
                    continue
                lo = ss.root_cutting_loop(inst, threads=threads, family="st", max_F=2, staged=True,
                                          time_limit=float("inf"), max_rounds=10**9, stall_rounds=10**9,
                                          private_leaves=flag)
                r = dict(lp=lo["lp_st"], stop=lo["stop_reason"], rounds=lo["rounds"],
                         cuts_added=lo["cuts_generated"], cuts_active=len(lo["cuts"]),
                         loop_time=lo["loop_time"], sep_time=lo["sep_time"], stats=lo["sep_stats"])
                res.setdefault(inst.name, {}).setdefault("ST2", {})[rule] = r
                with open(out, "w", encoding="utf-8") as fh:
                    json.dump(res, fh, indent=1)
                print(f"[{time.strftime('%H:%M:%S')}] {inst.name} {rule:6s}: lp {r['lp']:.4f} "
                      f"rounds {r['rounds']} loop {r['loop_time']:.1f}s sep {r['sep_time']:.1f}s", flush=True)
    return res


def summary(out=OUT, gap_dir="rand_results/gap_large"):
    """
    Print the comparison of the two rules: bound check against the published ST2 bounds (gap_dir), and the
    ratios stronger/published of separation time, loop time and candidates evaluated.
    Example output line: "separation time (geo mean)  5.15 s -> 4.42 s  (x0.859, faster on 50/50)"
      out      JSON written by run()
      gap_dir  folder with the published results of the gap experiment (runs.ST2.lp)
    Returns a dict with the ratios (geometric means for times, arithmetic mean for candidates).
    """
    res = json.load(open(out, encoding="utf-8"))
    gm = lambda xs: math.exp(sum(math.log(x) for x in xs) / len(xs))
    W = [d["ST2"]["weak"] for d in res.values()]
    S = [d["ST2"]["strong"] for d in res.values()]
    diff = max(max(abs(w["lp"] - p), abs(s["lp"] - p)) for w, s, p in
               ((d["ST2"]["weak"], d["ST2"]["strong"],
                 json.load(open(os.path.join(gap_dir, f"{name}.json"), encoding="utf-8"))["runs"]["ST2"]["lp"])
                for name, d in res.items()))
    out_d = {}
    print(f"{len(res)} instances; largest |bound - published ST2 bound| = {diff:.1e}; "
          f"stops: {sorted({r['stop'] for r in W + S})}")
    for key, label in (("sep_time", "separation time"), ("loop_time", "loop time")):
        ratio = gm([s[key] / w[key] for w, s in zip(W, S)])
        faster = sum(s[key] < w[key] for w, s in zip(W, S))
        out_d[key] = ratio
        print(f"{label + ' (geo mean)':28s} {gm([w[key] for w in W]):5.2f} s -> {gm([s[key] for s in S]):5.2f} s  "
              f"(x{ratio:.3f}, faster on {faster}/{len(W)})")
    cand = [s["stats"]["f2_evaluated"] / w["stats"]["f2_evaluated"] for w, s in zip(W, S)]
    out_d["candidates"] = statistics.mean(cand)
    print(f"{'|F| = 2 candidates evaluated':28s} x{statistics.mean(cand):.2f} on average "
          f"(from x{min(cand):.2f} to x{max(cand):.2f})")
    print(f"{'rounds (mean)':28s} {statistics.mean(w['rounds'] for w in W):.1f} -> "
          f"{statistics.mean(s['rounds'] for s in S):.1f}")
    print(f"{'cuts added (mean)':28s} {statistics.mean(w['cuts_added'] for w in W):.0f} -> "
          f"{statistics.mean(s['cuts_added'] for s in S):.0f}")
    return out_d


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--low-priority", action="store_true", help="below-normal priority, leave one core free")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    if not args.summary_only:
        if args.low_priority:
            set_low_priority()
        run(args.out, args.threads)
    summary(args.out)
