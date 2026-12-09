"""
Pilot for the solve experiment on random instances (random_instances.py, linear terms, uniform integer
coefficients): find the sizes where Gurobi alone is hard, and measure how long the root cutting loops take.
Work is done in order of priority, so that stopping the run early loses the least useful part:
  phase 1  Gurobi alone (standard linearization MILP), 1 h, on every instance   -> solve baseline
  phase 2  ST |F| <= 2 and RI root loops, capped at 1 h each, on every instance
  phase 3  ST |F| <= 3 (staged) root loop, capped at 1 h, smallest m first
The loop cap is only checked between rounds, so a loop can overrun it by one round.
One JSON per instance in <out>/ (resumable: finished steps are skipped). It has the format that
solve_bernasconi.py --reuse-base expects ('base' + settings time_limit / threads, Gurobi log in
<out>/logs/<instance>_base.log), and the cuts of each loop (with nonzero dual) for later reuse.

  python solve_random_pilot.py --low-priority              # default 8 instances, 5 threads
  python solve_random_pilot.py --tables-only
"""
import argparse
import csv
import json
import os
import platform
import time

import gap_bernasconi
import random_instances as rg
import solve_bernasconi
import st_separation as ss

NS = [40, 60]
MS = [1000, 2000, 4000, 8000]
GEN = dict(r_max=6, coef_range=100, linear=True, seed=0)
LOOPS = {"ST2": ("st", 2), "RI": ("ri", 2), "ST3": ("st", 3)}
PHASES = [["base"], ["ST2", "RI"], ["ST3"]]


def stamp():
    return time.strftime("%d/%m %H:%M:%S")


def load(path, inst, args):
    if os.path.exists(path):
        return json.load(open(path, encoding="utf-8"))
    return dict(instance=inst.name, n=inst.n, m=inst.m, generator=dict(GEN, rep=0),
                edge_sizes={c: sum(1 for e in inst.edges if len(e) == c) for c in range(2, GEN["r_max"] + 1)},
                settings=dict(time_limit=args.time_limit, threads=args.threads, loop_time_limit=args.time_limit,
                              gurobi="%d.%d.%d" % ss.gp.gurobi.version(), host=platform.node()),
                loops={})


def run_step(step, inst, res, args):
    if step == "base":
        log = os.path.join(args.out, "logs", f"{inst.name}_base.log")
        base = ss.solve_mip(inst, (), time_limit=args.time_limit, threads=args.threads, log_file=log)
        base["cut_stats"] = solve_bernasconi.parse_cut_stats(log)
        res["base"] = base
        print(f"[{stamp()}] {inst.name} base: {base['status']} t={base['runtime']:.0f}s primal={base['primal']} "
              f"dual={base['dual']:.1f} nodes={base['nodes']:.0f}", flush=True)
        return
    fam, max_F = LOOPS[step]
    loop = ss.root_cutting_loop(inst, threads=args.threads, family=fam, max_F=max_F, staged=True,
                                time_limit=args.time_limit, max_rounds=10**9, stall_rounds=10**9)
    kept = {}
    for c in loop["cuts"]:
        k = c.get("family", f"st|F|={len(c['F'])}")
        kept[k] = kept.get(k, 0) + 1
    res["lp_sl"] = loop["lp_sl"]
    res["loops"][step] = dict(lp=loop["lp_st"], stop=loop["stop_reason"], rounds=loop["rounds"],
                              loop_time=loop["loop_time"], sep_time=loop["sep_time"],
                              cuts_generated=loop["cuts_generated"], kept=kept, history=loop["history"],
                              cuts=[dict(f=c["f"], F=list(c["F"]), reps=list(c["reps"]), U=list(c["U"]),
                                         rhs=ss.cut_rhs(c), family=c.get("family", "st"), dual=c.get("dual"))
                                    for c in loop["cuts"]])
    print(f"[{stamp()}] {inst.name} {step}: LP={loop['lp_st']:.1f} (SL {loop['lp_sl']:.1f}) "
          f"stop={loop['stop_reason']} rounds={loop['rounds']} cuts={len(loop['cuts'])} "
          f"loop={loop['loop_time']:.0f}s", flush=True)


def make_table(out):
    rows = []
    for f in sorted(os.listdir(out)):
        if f.startswith("rand") and f.endswith(".json"):
            rows.append(json.load(open(os.path.join(out, f), encoding="utf-8")))
    rows.sort(key=lambda d: (d["m"], d["n"]))
    with open(os.path.join(out, "pilot.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["instance", "n", "m", "edge_sizes", "base_status", "base_time", "base_primal", "base_dual",
                    "base_nodes", "lp_sl"] + [f"{s}_{k}" for s in LOOPS for k in ("lp", "stop", "loop_time", "cuts",
                                                                                  "gap_closed_vs_primal")])
        for d in rows:
            b = d.get("base", {})
            line = [d["instance"], d["n"], d["m"], d["edge_sizes"], b.get("status"), b.get("runtime"),
                    b.get("primal"), b.get("dual"), b.get("nodes"), d.get("lp_sl")]
            for s in LOOPS:
                lp = d["loops"].get(s)
                if lp is None:
                    line += [None] * 5
                    continue
                gc = (gap_bernasconi.gap_closed(lp["lp"], d["lp_sl"], b["primal"]) if b.get("primal") is not None
                      else None)    # vs best primal: exact if base is optimal, otherwise a lower bound
                line += [lp["lp"], lp["stop"], lp["loop_time"], len(lp["cuts"]), gc]
            w.writerow(line)
    print(f"{len(rows)} instances, table written to {out}/pilot.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="rand_results/solve_pilot")
    ap.add_argument("--ns", default=",".join(map(str, NS)))
    ap.add_argument("--ms", default=",".join(map(str, MS)))
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--time-limit", type=float, default=3600.0, help="Gurobi alone and each loop (s)")
    ap.add_argument("--low-priority", action="store_true", help="run at below-normal priority")
    ap.add_argument("--tables-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "logs"), exist_ok=True)
    if args.low_priority:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    if not args.tables_only:
        import ri_separation
        for k in range(2, GEN["r_max"] + 1):       # pattern enumeration outside the timed loops
            ri_separation.ri_patterns(k, False)
        insts = sorted((rg.generate(n, m, 0, **GEN) for n in map(int, args.ns.split(","))
                        for m in map(int, args.ms.split(","))), key=lambda i: (i.m, i.n))
        print(f"[{stamp()}] {len(insts)} instances, threads={args.threads}, time limit {args.time_limit:.0f}s",
              flush=True)
        for phase in PHASES:
            for inst in insts:
                path = os.path.join(args.out, f"{inst.name}.json")
                for step in phase:
                    res = load(path, inst, args)
                    if step in res or step in res["loops"]:
                        continue
                    run_step(step, inst, res, args)
                    gap_bernasconi.save_json(res, path)
                make_table(args.out)
    make_table(args.out)
