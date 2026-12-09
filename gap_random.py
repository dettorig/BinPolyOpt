"""
Gap experiment on random instances (random_instances.py, setting of Del Pia-Di Gregorio, Algorithmica 2023):
the same relaxations and the same exact cutting loops as gap_bernasconi.py (SL, ST2, ST3, ST4, flower,
flower+ST4, RI, RI+ST4), on a grid of n and density m/n with several repetitions.
Reference = optimum computed by Gurobi (references.json in the output folder).
Gap closed is only defined when the SL bound is not already optimal; the summary reports how many
instances of each (n, m) have an SL gap and averages over those.

  python gap_random.py --out rand_results/gap
  python gap_random.py --tables-only --out rand_results/gap
"""
import argparse
import csv
import json
import os
import statistics
import time

import gap_bernasconi
import random_instances as rg

NS = [20, 30, 40, 50, 60]
RATIOS = [2, 4, 8, 16]
REPS = 5
GEN = dict(r_max=6, coef_range=100, linear=True, seed=0)
NAMES = [x[0] for x in gap_bernasconi.RELAXATIONS]


def grid(ns, ratios, reps):
    return sorted(((n, q * n, rep) for n in ns for q in ratios for rep in range(reps)),
                  key=lambda t: (t[1], t[0], t[2]))


def has_gap(d):
    return d.get("lp_sl") is not None and d["ref_primal"] - d["lp_sl"] > 1e-6


def make_tables(out):
    rows = []
    for f in sorted(os.listdir(out)):
        if f.startswith("rand") and f.endswith(".json"):
            d = json.load(open(os.path.join(out, f), encoding="utf-8"))
            if all(x in d["runs"] for x in NAMES):
                rows.append(d)
    if not rows:
        print("no results")
        return
    rows.sort(key=lambda d: (d["m"], d["n"], d["instance"]))
    with open(os.path.join(out, "results.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["instance", "n", "m", "ref_primal", "ref_proven_optimal", "lp_sl", "sl_gap"]
                   + [f"{x}_{k}" for x in NAMES for k in ("lp", "gap_closed", "loop_time", "rounds", "stop")])
        for d in rows:
            line = [d["instance"], d["n"], d["m"], d["ref_primal"], d["ref_proven_optimal"], d["lp_sl"],
                    d["ref_primal"] - d["lp_sl"]]
            for x in NAMES:
                r = d["runs"][x]
                line += [r["lp"], r["gap_closed"], r["loop_time"], r["rounds"], r["stop"]]
            w.writerow(line)

    # one row per (n, m): averages over the instances with an SL gap
    groups = {}
    for d in rows:
        groups.setdefault((d["n"], d["m"]), []).append(d)
    summ = []
    for (n, m), ds in sorted(groups.items(), key=lambda t: (t[0][1] // t[0][0], t[0][0])):
        g = [d for d in ds if has_gap(d)]
        s = dict(n=n, m=m, ratio=m // n, instances=len(ds), with_gap=len(g),
                 proven=sum(1 for d in ds if d["ref_proven_optimal"]))
        for x in NAMES:
            vals = [d["runs"][x]["gap_closed"] for d in g]
            s[f"{x}_mean"] = statistics.mean(vals) if vals else None
            s[f"{x}_min"] = min(vals) if vals else None
            s[f"{x}_time"] = statistics.mean(d["runs"][x]["loop_time"] for d in ds)
        summ.append(s)
    with open(os.path.join(out, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)

    f = lambda v, nd=1: "--" if v is None else f"{v:.{nd}f}"
    lines = [r"\begin{tabular}{rrrr" + "r" * len(NAMES) + "}", r"\toprule",
             r" & & & & \multicolumn{" + str(len(NAMES)) + r"}{c}{Mean gap closed (\%)} \\",
             r"\cmidrule(lr){5-" + str(4 + len(NAMES)) + "}",
             r"$n$ & $m$ & $m/n$ & gap & " + " & ".join(NAMES) + r" \\", r"\midrule"]
    for s in summ:
        lines.append(f"{s['n']} & {s['m']} & {s['ratio']} & {s['with_gap']}/{s['instances']} & "
                     + " & ".join(f(s[f'{x}_mean']) for x in NAMES) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"% gap = instances whose SL bound is not optimal; means are over those instances"]
    with open(os.path.join(out, "table_gap_random.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"{len(rows)} instances, tables written to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="rand_results/gap")
    ap.add_argument("--ns", default=",".join(map(str, NS)))
    ap.add_argument("--ratios", default=",".join(map(str, RATIOS)))
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--ref-time-limit", type=float, default=3600.0)
    ap.add_argument("--low-priority", action="store_true", help="run at below-normal priority")
    ap.add_argument("--tables-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.low_priority:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    if not args.tables_only:
        with open(os.path.join(args.out, "generator.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(GEN, ns=args.ns, ratios=args.ratios, reps=args.reps), fh, indent=1)
        # enumerate the RI / flower patterns once (k = 6 takes ~2 min) so no loop time includes it
        import ri_separation
        for k in range(2, GEN["r_max"] + 1):
            for flower in (False, True):
                ri_separation.ri_patterns(k, flower)
        cache = os.path.join(args.out, "references.json")
        todo = grid([int(x) for x in args.ns.split(",")], [int(x) for x in args.ratios.split(",")], args.reps)
        print(f"{len(todo)} instances", flush=True)
        for n, m, rep in todo:
            inst = rg.generate(n, m, rep, **GEN)
            ref = rg.solve_reference(inst, cache, time_limit=args.ref_time_limit, threads=args.threads)
            print(f"[{time.strftime('%d/%m %H:%M:%S')}] {inst.name} (n={n}, m={m}, optimum {ref['best_primal']}"
                  f"{'' if ref['proven_optimal'] else ' NOT PROVEN'}, MIP {ref['runtime']:.1f}s)", flush=True)
            res = gap_bernasconi.run_instance(inst, os.path.join(args.out, f"{inst.name}.json"), args.threads)
            res.setdefault("generator", dict(GEN, rep=rep))
            gap_bernasconi.save_json(res, os.path.join(args.out, f"{inst.name}.json"))
        make_tables(args.out)
    make_tables(args.out)
