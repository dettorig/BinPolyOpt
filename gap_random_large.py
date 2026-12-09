"""
Gap experiment on the 50 large random instances of the solve experiment (solve_random.py, results in
rand_results/solve), so that the paper can report the integrality gap and the Gurobi time on the same
instances.

  ST2, RI, ST3  taken from the root loops of the solve runs (exact: stop = no_violated_cut, checked)
  flower        new exact loop (flower inequalities, DKS 2020)
  RI+ST3        new exact loop: each round the RI separator first, ST |F| <= 3 (staged) only when no
                RI inequality is violated; stops when neither finds a violated inequality, so the bound
                is the exact bound of SL + RI + ST |F| <= 3
Loops run without time limit (fixpoint asserted). Reference = optimum proven in the solve experiment
(Gurobi alone, or a cut run when Gurobi alone hit the 1 h limit). Each instance is regenerated and its SL
bound checked against the one stored by the solve experiment (same instance).

Output <out>/: one JSON per instance (resumable per relaxation), results.csv, summary.txt,
table_gap_random_large.tex. Instances are processed rep by rep (rep 0 of all sizes, then rep 1, ...).
  python gap_random_large.py --low-priority
  python gap_random_large.py --tables-only
"""
import argparse
import csv
import json
import os
import statistics
import time

import gap_bernasconi
import random_instances as rg
import st_separation as ss
from solve_random import GEN, SIZES

OLD = ["ST2", "RI", "ST3"]                                   # from the solve-experiment loops
NEW = [("flower", "flower", 2), ("RI+ST3", ("ri", "st"), 3)]  # name, family, max_F
NAMES = ["ST2", "ST3", "flower", "RI", "RI+ST3"]             # column order in the tables
TOL = 1e-6


def stamp():
    return time.strftime("%d/%m %H:%M:%S")


def solve_optimum(sb):
    """Optimum proven by any run of the solve experiment (Gurobi alone first)."""
    for s in ["base"] + OLD:
        r = sb["runs"].get(s)
        if r is not None and r["status"] == "optimal":
            return r["primal"]
    return None


def init_result(inst, rep, solve_dir):
    sb = json.load(open(os.path.join(solve_dir, f"{inst.name}.json"), encoding="utf-8"))
    opt = solve_optimum(sb)
    assert opt is not None, f"{inst.name}: no proven optimum in the solve experiment"
    res = dict(instance=inst.name, n=inst.n, m=inst.m, rep=rep, generator=dict(GEN, rep=rep),
               opt=opt, lp_sl=sb["lp_sl"], runs={})
    for k in OLD:
        lo = sb["runs"][k]["loop"]
        assert lo["stop"] == "no_violated_cut", f"{inst.name} {k}: solve-experiment loop not at fixpoint"
        res["runs"][k] = dict(lp=lo["lp"], gap_closed=gap_bernasconi.gap_closed(lo["lp"], sb["lp_sl"], opt),
                              stop=lo["stop"], rounds=lo["rounds"], cuts_final=lo["cuts_final"],
                              loop_time=sb["runs"][k]["loop_time"], source="solve")
    return res


def run_new(name, fam, max_F, inst, res, threads):
    loop = ss.root_cutting_loop(inst, threads=threads, family=fam, max_F=max_F, staged=True,
                                time_limit=float("inf"), max_rounds=10**9, stall_rounds=10**9)
    # same instance as in the solve experiment: the SL bound must coincide
    assert abs(loop["lp_sl"] - res["lp_sl"]) <= TOL * max(1.0, abs(res["lp_sl"])), \
        f"{inst.name}: SL bound {loop['lp_sl']} differs from the solve experiment {res['lp_sl']}"
    assert loop["stop_reason"] == "no_violated_cut", f"{inst.name} {name}: loop not at fixpoint"
    kept = {}
    for c in loop["cuts"]:
        k = c.get("family", "st")
        k = f"st|F|={len(c['F'])}" if k == "st" else k
        kept[k] = kept.get(k, 0) + 1
    res["runs"][name] = dict(lp=loop["lp_st"], gap_closed=gap_bernasconi.gap_closed(loop["lp_st"], res["lp_sl"], res["opt"]),
                             stop=loop["stop_reason"], rounds=loop["rounds"], cuts_final=len(loop["cuts"]),
                             cuts_generated=loop["cuts_generated"], kept=kept, loop_time=loop["loop_time"],
                             sep_time=loop["sep_time"], source="new")
    r = res["runs"]
    print(f"[{stamp()}]   {name:7s} gap closed {r[name]['gap_closed']:7.3f}%  rounds {loop['rounds']}  "
          f"kept {kept}  loop {loop['loop_time']:.0f}s", flush=True)


def check(res):
    """Relaxation inclusions (minimization, larger LP = stronger): flower <= RI <= RI+ST3, ST3 <= RI+ST3."""
    r, warn = res["runs"], []
    eps = TOL * max(1.0, abs(res["lp_sl"]))
    for weak, strong in [("flower", "RI"), ("RI", "RI+ST3"), ("ST3", "RI+ST3"), ("ST2", "ST3")]:
        if weak in r and strong in r and r[weak]["lp"] > r[strong]["lp"] + eps:
            warn.append(f"{weak} > {strong}")
    return warn


def make_tables(out):
    rows = []
    for f in sorted(os.listdir(out)):
        if f.startswith("rand") and f.endswith(".json"):
            d = json.load(open(os.path.join(out, f), encoding="utf-8"))
            if all(x in d["runs"] for x in NAMES):
                rows.append(d)
    if not rows:
        print("no complete instances")
        return
    rows.sort(key=lambda d: (d["rep"], d["n"], d["m"]))
    with open(os.path.join(out, "results.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["instance", "n", "m", "rep", "opt", "lp_sl"]
                   + [f"{x}_{k}" for x in NAMES for k in ("lp", "gap_closed", "loop_time", "rounds", "cuts_final")])
        for d in rows:
            w.writerow([d["instance"], d["n"], d["m"], d["rep"], d["opt"], d["lp_sl"]]
                       + [d["runs"][x][k] for x in NAMES for k in ("lp", "gap_closed", "loop_time", "rounds", "cuts_final")])

    g = lambda d, x: d["runs"][x]["gap_closed"]
    groups = [(f"{n} x {m}", [d for d in rows if (d["n"], d["m"]) == (n, m)]) for n, m in SIZES]
    groups = [(t, ds) for t, ds in groups if ds] + [(f"all", rows)]
    lines = [f"Mean % of the SL gap closed ({len(rows)} complete instances; exact loops; reference = proven optimum)",
             f"{'n x m':10s} {'inst':>4s} " + " ".join(f"{x:>7s}" for x in NAMES)
             + "   RI+ST3-RI (mean/max)  RI+ST3-ST3 (mean/max)"]
    tex = [r"\begin{tabular}{lr" + "r" * len(NAMES) + "}", r"\toprule",
           r"$n \times m$ & inst. & " + " & ".join(NAMES) + r" \\", r"\midrule"]
    for title, ds in groups:
        means = [statistics.mean(g(d, x) for d in ds) for x in NAMES]
        add_st = [g(d, "RI+ST3") - g(d, "RI") for d in ds]
        add_ri = [g(d, "RI+ST3") - g(d, "ST3") for d in ds]
        lines.append(f"{title:10s} {len(ds):4d} " + " ".join(f"{v:7.1f}" for v in means)
                     + f"   {statistics.mean(add_st):6.2f} / {max(add_st):6.2f}"
                     + f"         {statistics.mean(add_ri):6.3f} / {max(add_ri):6.3f}")
        tex_title = title.replace(" x ", r" $\times$ ")
        tex.append((r"\midrule " if title == "all" else "") + f"{tex_title} & {len(ds)} & "
                   + " & ".join(f"{v:.1f}" for v in means) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    eps = lambda d: TOL * max(1.0, abs(d["lp_sl"]))
    lines += ["",
              f"RI+ST3 > RI  on {sum(d['runs']['RI+ST3']['lp'] > d['runs']['RI']['lp'] + eps(d) for d in rows)}/{len(rows)}",
              f"RI+ST3 > ST3 on {sum(d['runs']['RI+ST3']['lp'] > d['runs']['ST3']['lp'] + eps(d) for d in rows)}/{len(rows)}",
              f"RI > flower  on {sum(d['runs']['RI']['lp'] > d['runs']['flower']['lp'] + eps(d) for d in rows)}/{len(rows)}",
              "Mean loop time (s): " + "  ".join(f"{x} {statistics.mean(d['runs'][x]['loop_time'] for d in rows):.1f}"
                                                 for x in NAMES)]
    warns = [(d["instance"], w) for d in rows for w in check(d)]
    lines.append("Inclusion checks: " + ("all OK" if not warns else f"VIOLATED {warns}"))
    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(out, "table_gap_random_large.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(tex) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="rand_results/gap_large")
    ap.add_argument("--solve-dir", default="rand_results/solve", help="folder with the solve-experiment JSONs")
    ap.add_argument("--sizes", default=",".join(f"{n}x{m}" for n, m in SIZES))
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--relaxations", default=",".join(x[0] for x in NEW), help="subset of the new loops to run")
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--low-priority", action="store_true", help="below-normal priority, leave one core free")
    ap.add_argument("--tables-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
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
            for flower in (False, True):
                ri_separation.ri_patterns(k, flower)
        todo = [x for x in NEW if x[0] in args.relaxations.split(",")]
        sizes = [tuple(map(int, s.split("x"))) for s in args.sizes.split(",")]
        print(f"[{stamp()}] sizes {sizes}, reps {args.reps}, new loops {[x[0] for x in todo]}, "
              f"threads {args.threads}", flush=True)
        for rep in range(args.reps):
            for n, m in sizes:
                inst = rg.generate(n, m, rep, **GEN)
                path = os.path.join(args.out, f"{inst.name}.json")
                res = (json.load(open(path, encoding="utf-8")) if os.path.exists(path)
                       else init_result(inst, rep, args.solve_dir))
                missing = [x for x in todo if x[0] not in res["runs"]]
                if missing:
                    print(f"[{stamp()}] {inst.name}", flush=True)
                for name, fam, max_F in missing:
                    run_new(name, fam, max_F, inst, res, args.threads)
                    gap_bernasconi.save_json(res, path)
                for w in check(res):
                    print(f"[{stamp()}]   WARNING {inst.name}: {w}", flush=True)
            make_tables(args.out)           # after every rep: tables always cover the finished instances
    else:
        make_tables(args.out)
