"""
Bound of SL + RI + OB2 on the 50 large random instances (article, Section 6.3), where OB2 are the odd
beta-cycle inequalities with a single negative hyperedge and a beta-cycle of length 3, that is, the
spanning-tree inequalities with |F| = 2 that are odd beta-cycle inequalities (see ob_separation.py).
It measures how much of the difference between ST2 and RI comes from these inequalities.

Exact loop, as for RI+ST3 in gap_random_large.py: each round the RI separator first, the OB2 separator only
when no RI inequality is violated; it stops when neither finds a violated inequality (no time or round
limit, fixpoint asserted), so the bound is the exact bound of SL + RI + OB2.
Reference values (optimum, SL bound, ST2 / RI / RI+ST3 results) are read from rand_results/gap_large;
each instance is regenerated and its SL bound checked against the stored one.
Inclusion checks per instance: RI <= RI+OB2 <= RI+ST3 (OB2 is contained in ST2, hence in ST3).

Output <out>/: one JSON per instance (resumable), summary.txt.
  python gap_ri_ob2.py --low-priority                          # all 50 instances
  python gap_ri_ob2.py --instances rand40.1250.0 --out <dir>   # one instance (pilot)
  python gap_ri_ob2.py --summary-only
Example of summary line: "RI+OB2  gap closed 80.1" (mean % of the SL gap closed over the finished instances).
"""
import argparse
import json
import os
import statistics
import time

import gap_bernasconi
import random_instances as rg
import st_separation as ss
from solve_random import GEN, SIZES

NAME = "RI+OB2"
REF = ["RI", "ST2", "RI+ST3"]          # columns copied from gap_large for the comparison
TOL = 1e-6


def stamp():
    return time.strftime("%d/%m %H:%M:%S")


def run_instance(inst, gap_dir, threads):
    """Run the RI+OB2 loop on inst and return the result dict (reference values from gap_dir).

    inst: random_instances instance; gap_dir: folder with the gap_large JSONs; threads: Gurobi threads.
    Example: run_instance(rg.generate(40, 1250, 0, **GEN), "rand_results/gap_large", 5)["runs"]["RI+OB2"]
    -> {"lp": ..., "gap_closed": ..., "rounds": ..., ...}.
    """
    ref = json.load(open(os.path.join(gap_dir, f"{inst.name}.json"), encoding="utf-8"))
    res = dict(instance=inst.name, n=inst.n, m=inst.m, rep=ref["rep"], generator=ref["generator"],
               opt=ref["opt"], lp_sl=ref["lp_sl"],
               runs={k: dict(lp=ref["runs"][k]["lp"], gap_closed=ref["runs"][k]["gap_closed"], source="gap_large")
                     for k in REF})
    loop = ss.root_cutting_loop(inst, threads=threads, family=("ri", "ob"), staged=True,
                                time_limit=float("inf"), max_rounds=10**9, stall_rounds=10**9)
    assert abs(loop["lp_sl"] - res["lp_sl"]) <= TOL * max(1.0, abs(res["lp_sl"])), \
        f"{inst.name}: SL bound {loop['lp_sl']} differs from the stored {res['lp_sl']}"
    assert loop["stop_reason"] == "no_violated_cut", f"{inst.name}: loop not at fixpoint"
    kept = {}
    for c in loop["cuts"]:
        kept[c.get("family", "?")] = kept.get(c.get("family", "?"), 0) + 1
    res["runs"][NAME] = dict(lp=loop["lp_st"], gap_closed=gap_bernasconi.gap_closed(loop["lp_st"], res["lp_sl"], res["opt"]),
                             stop=loop["stop_reason"], rounds=loop["rounds"], cuts_final=len(loop["cuts"]),
                             cuts_generated=loop["cuts_generated"], kept=kept, loop_time=loop["loop_time"],
                             sep_time=loop["sep_time"])
    return res


def check(res):
    """Inclusions (minimization, larger LP = stronger): RI <= RI+OB2 <= RI+ST3. Returns list of warnings."""
    r, eps = res["runs"], TOL * max(1.0, abs(res["lp_sl"]))
    return [f"{a} > {b}" for a, b in [("RI", NAME), (NAME, "RI+ST3")] if r[a]["lp"] > r[b]["lp"] + eps]


def summary(out):
    rows = []
    for fn in sorted(os.listdir(out)):
        if fn.startswith("rand") and fn.endswith(".json"):
            rows.append(json.load(open(os.path.join(out, fn), encoding="utf-8")))
    if not rows:
        print("no finished instances")
        return
    cols = ["RI", NAME, "ST2", "RI+ST3"]
    g = lambda d, x: d["runs"][x]["gap_closed"]
    lines = [f"Mean % of the SL gap closed ({len(rows)} instances; exact loops)",
             f"{'n x m':10s} {'inst':>4s} " + " ".join(f"{x:>7s}" for x in cols)]
    groups = [(f"{n} x {m}", [d for d in rows if (d["n"], d["m"]) == (n, m)]) for n, m in SIZES]
    for title, ds in [(t, ds) for t, ds in groups if ds] + [("all", rows)]:
        lines.append(f"{title:10s} {len(ds):4d} " + " ".join(f"{statistics.mean(g(d, x) for d in ds):7.1f}" for x in cols))
    diff = [g(d, "ST2") - g(d, NAME) for d in rows]
    eps = lambda d: TOL * max(1.0, abs(d["lp_sl"]))
    rr = [d["runs"][NAME] for d in rows]
    lines += ["",
              f"ST2 - RI+OB2 (points): mean {statistics.mean(diff):.3f}, min {min(diff):.3f}, max {max(diff):.3f}",
              f"RI+OB2 > RI on {sum(d['runs'][NAME]['lp'] > d['runs']['RI']['lp'] + eps(d) for d in rows)}/{len(rows)}; "
              f"RI+OB2 >= ST2 on {sum(d['runs'][NAME]['lp'] >= d['runs']['ST2']['lp'] - eps(d) for d in rows)}/{len(rows)}",
              f"RI+OB2 loop: rounds mean {statistics.mean(r['rounds'] for r in rr):.1f}, "
              f"time geo mean {statistics.geometric_mean(r['loop_time'] for r in rr):.1f} s, "
              f"cuts added mean {statistics.mean(r['cuts_generated'] for r in rr):,.0f}",
              "Inclusion checks: " + ("all OK" if not any(check(d) for d in rows)
                                      else f"VIOLATED {[(d['instance'], check(d)) for d in rows if check(d)]}")]
    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="rand_results/ri_ob2")
    ap.add_argument("--gap-dir", default="rand_results/gap_large", help="folder with the gap_large JSONs")
    ap.add_argument("--instances", default=None, help="comma-separated names (default: all 50, rep by rep)")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--low-priority", action="store_true", help="below-normal priority, leave one core free")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.low_priority:
        import psutil
        p = psutil.Process()
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
        ncpu = psutil.cpu_count()
        if ncpu and ncpu > 2:
            p.cpu_affinity(list(range(ncpu - ncpu // psutil.cpu_count(logical=False))))   # all but one core
    if not args.summary_only:
        import ri_separation
        for k in range(2, GEN["r_max"] + 1):       # pattern enumeration outside the timed loops
            ri_separation.ri_patterns(k, False)
        todo = [(n, m, rep) for rep in range(args.reps) for n, m in SIZES]
        if args.instances:
            names = args.instances.split(",")
            todo = [t for t in todo if f"rand{t[0]}.{t[1]}.{t[2]}" in names]
        print(f"[{stamp()}] {len(todo)} instances, threads {args.threads}", flush=True)
        for n, m, rep in todo:
            inst = rg.generate(n, m, rep, **GEN)
            path = os.path.join(args.out, f"{inst.name}.json")
            if os.path.exists(path):
                continue
            res = run_instance(inst, args.gap_dir, args.threads)
            gap_bernasconi.save_json(res, path)
            r = res["runs"]
            print(f"[{stamp()}] {inst.name}: RI {r['RI']['gap_closed']:6.2f}  {NAME} {r[NAME]['gap_closed']:6.2f}  "
                  f"ST2 {r['ST2']['gap_closed']:6.2f}  RI+ST3 {r['RI+ST3']['gap_closed']:6.2f}  "
                  f"rounds {r[NAME]['rounds']}  kept {r[NAME]['kept']}  loop {r[NAME]['loop_time']:.0f}s"
                  + "".join(f"  WARNING {w}" for w in check(res)), flush=True)
    summary(args.out)
