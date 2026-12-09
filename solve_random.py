"""
Solve experiment on random instances (random_instances.py: linear terms, integer coefficients uniform in
{-100..100}\\{0}, |e| <= 6): does Gurobi solve faster with our root cuts?
Per instance, 1 h each, same threads and seed:
  base  Gurobi alone on the standard linearization MILP
  ST2   exact root loop with spanning-tree cuts |F| <= 2, then Gurobi with all cuts of nonzero dual
        as user cuts (Lazy = -1); the loop time counts inside the hour (Gurobi gets the rest)
  RI    the same with running-intersection cuts
Sizes are fixed in advance (chosen from Gurobi-alone times of the pilot, never from cut runs) and every
generated instance is reported. Instances are processed repetition by repetition (rep 0 of all sizes,
then rep 1, ...), all three runs per instance, so stopping early leaves complete comparisons that
cover all sizes equally. One JSON per instance (resumable per run), Gurobi logs in <out>/logs/.

  python solve_random.py --low-priority                 # 5 sizes x --reps, 5 threads
  python solve_random.py --tables-only
"""
import argparse
import csv
import json
import math
import os
import platform
import time

import gap_bernasconi
import random_instances as rg
import solve_bernasconi
import st_separation as ss

SIZES = [(40, 1250), (40, 1500), (40, 1750), (60, 1250), (60, 1500)]
GEN = dict(r_max=6, coef_range=100, linear=True, seed=0)
CUT_RUNS = {"ST2": ("st", 2), "RI": ("ri", 2), "ST3": ("st", 3)}   # ST3 added 2026-11 (staged |F| <= 3)
STEPS = ["base"] + list(CUT_RUNS)
REQUIRED = ["base", "ST2", "RI"]       # an instance counts as complete with these; ST3 is reported where present


def stamp():
    return time.strftime("%d/%m %H:%M:%S")


def run_step(step, inst, res, args):
    logs = os.path.join(args.out, "logs")
    if step == "base":
        log = os.path.join(logs, f"{inst.name}_base.log")
        r = ss.solve_mip(inst, (), time_limit=args.time_limit, threads=args.threads, log_file=log)
        r["cut_stats"] = solve_bernasconi.parse_cut_stats(log)
        r["total_time"] = r["runtime"]
        res["runs"]["base"] = r
        print(f"[{stamp()}] {inst.name} base: {r['status']} t={r['runtime']:.0f}s nodes={r['nodes']:.0f} "
              f"primal={r['primal']} dual={r['dual']:.1f}", flush=True)
        return
    fam, max_F = CUT_RUNS[step]
    loop = ss.root_cutting_loop(inst, threads=args.threads, family=fam, max_F=max_F, staged=True,
                                time_limit=args.time_limit, max_rounds=10**9, stall_rounds=10**9)
    cuts = loop["cuts"]
    remaining = args.time_limit - loop["loop_time"]
    log = os.path.join(logs, f"{inst.name}_{step}.log")
    if remaining <= 1.0:          # the loop used the whole hour: its LP value is the dual bound
        r = dict(status="time_limit_in_loop", runtime=0.0, nodes=0, primal=None, dual=loop["lp_st"], gap=None,
                 n_cuts=len(cuts), cut_mode="user", max_mem_gb=None, cut_stats=None)
    else:
        r = ss.solve_mip(inst, cuts, time_limit=remaining, threads=args.threads, log_file=log, cut_mode="user")
        r["cut_stats"] = solve_bernasconi.parse_cut_stats(log)
    r["user_cuts_applied"] = (r["cut_stats"] or {}).get("User", 0)
    r["loop_time"] = loop["loop_time"]
    r["total_time"] = loop["loop_time"] + r["runtime"]
    r["loop"] = dict(lp_sl=loop["lp_sl"], lp=loop["lp_st"], stop=loop["stop_reason"], rounds=loop["rounds"],
                     cuts_generated=loop["cuts_generated"], cuts_final=len(cuts), sep_time=loop["sep_time"])
    r["cuts"] = [dict(f=c["f"], F=list(c["F"]), reps=list(c["reps"]), U=list(c["U"]), rhs=ss.cut_rhs(c),
                      family=c.get("family", "st"), dual=c.get("dual")) for c in cuts]
    res["lp_sl"] = loop["lp_sl"]
    res["runs"][step] = r
    print(f"[{stamp()}] {inst.name} {step}: {r['status']} total={r['total_time']:.0f}s (loop {loop['loop_time']:.0f}s, "
          f"{len(cuts)} cuts, applied {r['user_cuts_applied']}) nodes={r['nodes']:.0f} primal={r['primal']} "
          f"dual={r['dual']:.1f}", flush=True)


def sgm(times, shift=10.0):
    """Shifted geometric mean, the usual summary of MIP running times (unsolved runs count as the limit)."""
    return math.exp(sum(math.log(t + shift) for t in times) / len(times)) - shift if times else None


def make_tables(out, time_limit=3600.0):
    rows = [json.load(open(os.path.join(out, f), encoding="utf-8"))
            for f in sorted(os.listdir(out)) if f.startswith("rand") and f.endswith(".json")]
    rows = [d for d in rows if all(s in d["runs"] for s in REQUIRED)]       # complete comparisons only
    if not rows:
        print("no complete instances")
        return
    rows.sort(key=lambda d: (d["generator"]["rep"], d["n"], d["m"]))
    t = lambda d, s: d["runs"][s]["total_time"] if d["runs"][s]["status"] == "optimal" else time_limit
    # Gurobi time after the loop (unsolved = what was left of the hour): value of the cuts without separation cost
    tm = lambda d, s: d["runs"][s]["runtime"] if d["runs"][s]["status"] == "optimal" else time_limit
    keys = ("status", "total_time", "loop_time", "mip_time", "nodes", "primal", "dual", "cuts_given",
            "user_cuts_applied", "root_lp", "gap_closed")
    with open(os.path.join(out, "results.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["instance", "n", "m", "rep", "lp_sl"] + [f"{s}_{k}" for s in STEPS for k in keys])
        for d in rows:
            line = [d["instance"], d["n"], d["m"], d["generator"]["rep"], d.get("lp_sl")]
            b = d["runs"]["base"]
            opt = b["primal"] if b["status"] == "optimal" else None
            if opt is None:      # base unsolved: optimum from any cut run that proved it
                opt = next((d["runs"][s]["primal"] for s in STEPS
                            if s in d["runs"] and d["runs"][s]["status"] == "optimal"), None)
            for s in STEPS:
                r = d["runs"].get(s)
                if r is None:
                    line += [None] * len(keys)
                    continue
                lp = r.get("loop", {}).get("lp")
                line += [r["status"], r["total_time"], r.get("loop_time"), r["runtime"], r["nodes"], r["primal"],
                         r["dual"], r.get("n_cuts"), r.get("user_cuts_applied"), lp,
                         gap_bernasconi.gap_closed(lp, d["lp_sl"], opt) if lp is not None and opt is not None else None]
            w.writerow(line)
    # summary: shifted geometric mean of total time, overall and by Gurobi-alone time bracket;
    # first on all complete instances (base, ST2, RI), then on the subset that also has every other run
    brackets = [("all", 0, float("inf")), ("base < 60 s", 0, 60), ("60 s <= base < 1 h", 60, time_limit),
                ("base >= 1 h (unsolved)", time_limit, float("inf"))]
    lines = []
    full = [d for d in rows if all(s in d["runs"] for s in STEPS)]
    for title, subset, steps in [(f"runs {', '.join(REQUIRED)}", rows, REQUIRED),
                                 (f"runs {', '.join(STEPS)} (same instances)", full, STEPS)]:
        if not subset or (steps is STEPS and STEPS == REQUIRED):
            continue
        lines.append(f"== {title}: total time incl. loop ==")
        for name, lo, hi in brackets:
            ds = [d for d in subset if lo <= t(d, "base") < hi]
            if not ds:
                continue
            cell = "  ".join(f"{s} {sgm([t(d, s) for d in ds]):7.1f}s" for s in steps)
            solved = "  ".join(f"{s} {sum(d['runs'][s]['status'] == 'optimal' for d in ds)}" for s in steps)
            lines.append(f"{name:24s} n={len(ds):3d}  SGM time: {cell}   solved: {solved}")
        cut_steps = [s for s in steps if s != "base"]
        lines.append(f"{'all, Gurobi after loop':24s} n={len(subset):3d}  SGM time: "
                     + "  ".join(f"{s} {sgm([tm(d, s) for d in subset]):7.1f}s" for s in cut_steps))
    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"{len(rows)} complete instances, tables written to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="rand_results/solve")
    ap.add_argument("--sizes", default=",".join(f"{n}x{m}" for n, m in SIZES), help="e.g. 40x1250,60x1500")
    ap.add_argument("--reps", type=int, default=5, help="repetitions 0..reps-1 (raise later to add more)")
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--time-limit", type=float, default=3600.0, help="per run, loop time included")
    ap.add_argument("--low-priority", action="store_true", help="below-normal priority, leave one core free")
    ap.add_argument("--tables-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "logs"), exist_ok=True)
    if args.low_priority:
        import psutil
        p = psutil.Process()
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
        ncpu = psutil.cpu_count()
        if ncpu and ncpu > 2:
            p.cpu_affinity(list(range(ncpu - ncpu // psutil.cpu_count(logical=False))))   # all but one core
    if not args.tables_only:
        import ri_separation
        for k in range(2, GEN["r_max"] + 1):       # pattern enumeration outside the timed loops
            ri_separation.ri_patterns(k, False)
        sizes = [tuple(map(int, s.split("x"))) for s in args.sizes.split(",")]
        print(f"[{stamp()}] sizes {sizes}, reps {args.reps}, threads {args.threads}, "
              f"time limit {args.time_limit:.0f}s", flush=True)
        for rep in range(args.reps):
            for n, m in sizes:
                inst = rg.generate(n, m, rep, **GEN)
                path = os.path.join(args.out, f"{inst.name}.json")
                res = (json.load(open(path, encoding="utf-8")) if os.path.exists(path) else
                       dict(instance=inst.name, n=n, m=m, generator=dict(GEN, rep=rep),
                            edge_sizes={c: sum(1 for e in inst.edges if len(e) == c)
                                        for c in range(2, GEN["r_max"] + 1)},
                            settings=dict(time_limit=args.time_limit, threads=args.threads, seed=0,
                                          cut_mode="user", gurobi="%d.%d.%d" % ss.gp.gurobi.version(),
                                          host=platform.node()),
                            runs={}))
                for step in STEPS:
                    if step not in res["runs"]:
                        run_step(step, inst, res, args)
                        gap_bernasconi.save_json(res, path)
            make_tables(args.out, args.time_limit)
    make_tables(args.out, args.time_limit)
