"""
Solve experiment on the Bernasconi instances: Gurobi on the standard linearization (binary z_v) without cuts
("base") and with the cuts of an exact root cutting loop ("st" key, whatever the family), 1 h each.
  * root loop: no cap of its own (exact fixpoint), but its time counts inside the time limit of the
    cut run; Gurobi gets the remaining time. All cuts with a nonzero dual at the final LP are given
    to Gurobi, as user cuts (Lazy = -1) by default (--keep-cuts < 1 keeps only the largest duals).
  * the baseline does not depend on the cut family: compute it once and reuse it with --reuse-base.
Results are written per instance to <out>/<instance>.json (runs are resumable: finished instances are
skipped unless --force). Gurobi logs go to <out>/logs/. The gap experiment (exact gap of all
relaxations) is in gap_bernasconi.py.

Plan (the 33 instances with <= 15,000 edges, 1 h, 6 threads; solve_bernasconi_all.sh / .ps1 do all of it):
  python solve_bernasconi.py --family st --max-F 2 --out bern_results/solve_st2
  python solve_bernasconi.py --family st --max-F 3 --out bern_results/solve_st3 --reuse-base bern_results/solve_st2
  python solve_bernasconi.py --family st --max-F 4 --out bern_results/solve_st4 --reuse-base bern_results/solve_st2
  python solve_bernasconi.py --family flower       --out bern_results/solve_flower --reuse-base bern_results/solve_st2
  python solve_bernasconi.py --family ri           --out bern_results/solve_ri     --reuse-base bern_results/solve_st2
  python solve_bernasconi.py --tables-only         --out bern_results/solve_st2
"""
import argparse
import csv
import json
import math
import os
import platform
import time

import bern_instances as bi
import st_separation as ss


MAX_M_UPTO15K = 15000     # 'upto15k': the 33 instances with at most 15,000 edges (those of the gap experiment)


def select_instances(spec):
    if spec == "all":
        return list(bi.INSTANCES)
    if spec == "pilot":
        return [(n, r) for n, r in bi.INSTANCES if n in (20, 25)]
    if spec == "upto15k":
        refs = bi.load_references()
        return [(n, r) for n, r in bi.INSTANCES if bi.load_instance(n, r, refs).m <= MAX_M_UPTO15K]
    out = []
    for tok in spec.split(","):
        tok = tok.strip().replace("bern", "")
        if "." in tok:
            n, r = tok.split(".")
            out.append((int(n), int(r)))
        else:                                   # e.g. "30" = all instances with n = 30
            out += [(n, r) for n, r in bi.INSTANCES if n == int(tok)]
    return out


def parse_cut_stats(log_path):
    """
    Read the final 'Cutting planes:' summary of a Gurobi log, e.g. {'User': 540, 'MIR': 14, ...}.
    'User' is Gurobi's count of applications of our ST cuts (when passed as user cuts), at the root
    or in the tree. It is NOT the number of distinct cuts used: the same cut can be applied several
    times (e.g. re-added after being purged), so it can exceed the number of cuts given.
    Returns None if the log or the summary is missing.
    """
    if not log_path or not os.path.exists(log_path):
        return None
    with open(log_path, encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    starts = [i for i, l in enumerate(lines) if l.strip() == "Cutting planes:"]
    if not starts:
        return {}
    stats = {}
    for l in lines[starts[-1] + 1:]:
        if ":" not in l or not l.startswith("  "):
            break
        name, val = l.strip().rsplit(":", 1)
        try:
            stats[name.strip()] = int(val)
        except ValueError:
            break
    return stats


def gap_closed(lp_sl, lp_st, ref):
    if ref is None or ref - lp_sl <= 1e-9:
        return None
    return 100.0 * (lp_st - lp_sl) / (ref - lp_sl)


def run_instance(n, r, args, refs):
    inst = bi.load_instance(n, r, refs)
    ref = inst.ref
    res = dict(instance=inst.name, n=inst.n, m=inst.m, ref_primal=ref.get("best_primal"),
               ref_dual=ref.get("best_dual"), ref_proven_optimal=ref.get("proven_optimal"),
               settings=dict(time_limit=args.time_limit, threads=args.threads, lengths=args.lengths,
                             max_neighbors=args.max_neighbors, loop_time_limit=args.loop_time_limit,
                             max_cuts_per_round=args.max_cuts_per_round, max_rounds=args.max_rounds,
                             cut_mode=args.cut_mode, keep_cuts=args.keep_cuts, stall_rounds=args.stall_rounds,
                             max_F=args.max_F, max_middles=args.max_middles, family=args.family,
                             staged=not args.unstaged,
                             gurobi="%d.%d.%d" % ss.gp.gurobi.version(), host=platform.node()))
    print(f"[{time.strftime('%H:%M:%S')}] {inst.name}: n={inst.n} m={inst.m}  family={args.family}", flush=True)

    # --- A) root cutting loop (its time counts inside the MIP time limit of the cut run)
    loop_limit = args.time_limit if args.loop_time_limit is None else args.loop_time_limit
    loop = ss.root_cutting_loop(inst, threads=args.threads, lengths=args.lengths,
                                max_rounds=args.max_rounds, max_cuts_per_round=args.max_cuts_per_round,
                                time_limit=loop_limit, max_neighbors=args.max_neighbors,
                                stall_rounds=args.stall_rounds, max_F=args.max_F,
                                max_middles=args.max_middles, family=args.family, staged=not args.unstaged)
    res["loop"] = {k: v for k, v in loop.items() if k != "cuts"}
    res["loop"]["cuts_final"] = len(loop["cuts"])
    res["gap_closed_pct"] = gap_closed(loop["lp_sl"], loop["lp_st"], ref.get("best_primal"))
    res["cuts"] = [dict(f=c["f"], F=list(c["F"]), reps=list(c["reps"]), U=list(c["U"]), rhs=ss.cut_rhs(c),
                        family=c.get("family", "st"), dual=c.get("dual")) for c in loop["cuts"]]
    gc = res["gap_closed_pct"]
    print(f"    LP_SL={loop['lp_sl']:.2f}  LP_ST={loop['lp_st']:.2f}  ref={ref.get('best_primal')}  "
          f"gap closed={'n/a' if gc is None else f'{gc:.1f}%'}  cuts={len(loop['cuts'])}  "
          f"rounds={loop['rounds']} ({loop['stop_reason']})  loop={loop['loop_time']:.1f}s", flush=True)

    if args.verify and inst.n <= 24 and loop["cuts"]:
        nv, nt = ss.verify_cuts_bruteforce(inst, loop["cuts"])
        res["verify"] = dict(violated=nv, tight=nt, checked=len(loop["cuts"]))
        print(f"    brute-force check: {nv} invalid, {nt}/{len(loop['cuts'])} tight", flush=True)
        assert nv == 0, "invalid cut generated"

    # --- cuts handed to the MIP: the strongest fraction, ranked by dual multiplier
    mip_cuts = loop["cuts"]
    if args.keep_cuts < 1.0 and mip_cuts:
        mip_cuts = mip_cuts[:max(1, math.ceil(args.keep_cuts * len(mip_cuts)))]
        lp, zv, ze = ss.build_standard_linearization(inst, binary=False, threads=args.threads)
        for c in mip_cuts:
            lhs, rhs = ss.cut_expression(c, zv, ze)
            lp.addConstr(lhs <= rhs)
        lp.optimize()
        res["lp_kept"] = lp.ObjVal
        res["gap_closed_kept_pct"] = gap_closed(loop["lp_sl"], lp.ObjVal, ref.get("best_primal"))
        lp.dispose()
        print(f"    kept {len(mip_cuts)}/{len(loop['cuts'])} cuts: LP={res['lp_kept']:.2f} "
              f"gap closed={res['gap_closed_kept_pct']:.1f}%", flush=True)
    res["mip_cuts"] = len(mip_cuts)

    # --- B) MIP runs
    if not args.skip_mip:
        logs = os.path.join(args.out, "logs")
        os.makedirs(logs, exist_ok=True)
        base = None
        if args.reuse_base:                    # identical baseline run from an earlier experiment
            p = os.path.join(args.reuse_base, f"{inst.name}.json")
            if os.path.exists(p):
                with open(p, encoding="utf-8") as fh:
                    old = json.load(fh)
                s = old.get("settings", {})
                if "base" in old and s.get("time_limit") == args.time_limit and s.get("threads") == args.threads:
                    base = dict(old["base"], reused_from=args.reuse_base)
        if base is None:
            base = ss.solve_mip(inst, (), time_limit=args.time_limit, threads=args.threads,
                                log_file=os.path.join(logs, f"{inst.name}_base.log"))
            base["cut_stats"] = parse_cut_stats(os.path.join(logs, f"{inst.name}_base.log"))
        elif base.get("cut_stats") is None:
            base["cut_stats"] = parse_cut_stats(os.path.join(args.reuse_base, "logs", f"{inst.name}_base.log"))
        res["base"] = base
        print(f"    base: {base['status']:10s} t={base['runtime']:.1f}s primal={base['primal']} "
              f"dual={base['dual']:.2f} nodes={base['nodes']:.0f}"
              f"{' (reused)' if 'reused_from' in base else ''}", flush=True)
        remaining = args.time_limit - loop["loop_time"]
        if remaining <= 1.0:
            # the root loop used the whole time limit: no MIP; the loop's LP value is a valid dual bound
            st = dict(status="time_limit_in_loop", runtime=0.0, nodes=0, n_cuts=len(mip_cuts),
                      cut_mode=args.cut_mode, primal=None, dual=loop["lp_st"], gap=None, max_mem_gb=None)
        else:
            st = ss.solve_mip(inst, mip_cuts, time_limit=remaining, threads=args.threads,
                              log_file=os.path.join(logs, f"{inst.name}_st.log"), cut_mode=args.cut_mode)
        st["loop_time"] = loop["loop_time"]
        st["total_time"] = loop["loop_time"] + st["runtime"]
        st["cut_stats"] = parse_cut_stats(os.path.join(logs, f"{inst.name}_st.log"))
        if args.cut_mode == "user":
            st["user_cuts_applied"] = (st["cut_stats"] or {}).get("User", 0)
        res["st"] = st
        used = (f" user-cut applications={st['user_cuts_applied']} (cuts given {len(mip_cuts)})"
                if args.cut_mode == "user" else "")
        print(f"    +ST:  {st['status']:10s} t={st['total_time']:.1f}s (loop {loop['loop_time']:.1f}s) "
              f"primal={st['primal']} dual={st['dual']:.2f} nodes={st['nodes']:.0f}{used}", flush=True)
    return res


# ----------------------------------------------------------------------------- tables

def _fmt(x, nd=0):
    if x is None:
        return "--"
    return f"{x:.{nd}f}"


def make_tables(out_dir):
    rows = []
    for n, r in bi.INSTANCES:
        p = os.path.join(out_dir, f"{bi.short_name(n, r)}.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                rows.append(json.load(fh))
    if not rows:
        print("no results found")
        return

    # cut statistics for runs saved before they were recorded: read them from the Gurobi logs
    for d in rows:
        b, s = d.get("base"), d.get("st")
        if b is not None and b.get("cut_stats") is None:
            b["cut_stats"] = parse_cut_stats(os.path.join(b.get("reused_from", out_dir), "logs",
                                                          f"{d['instance']}_base.log"))
        if s is not None and s.get("cut_stats") is None:
            s["cut_stats"] = parse_cut_stats(os.path.join(out_dir, "logs", f"{d['instance']}_st.log"))
        if s is not None and s.get("cut_mode") == "user" and "user_cuts_applied" not in s:
            s["user_cuts_applied"] = (s["cut_stats"] or {}).get("User", 0)

    def used(d):
        """'applications/given' for user cuts (Gurobi counts applications, not distinct cuts),
        'given' for cuts added as constraints."""
        given = d.get("mip_cuts", d["loop"]["cuts_final"])
        s = d.get("st") or {}
        return f"{s['user_cuts_applied']}/{given}" if "user_cuts_applied" in s else f"{given}"

    def gurobi_cuts(x):
        """Number of Gurobi's own cuts applied (all families except our user cuts)."""
        st_ = (x or {}).get("cut_stats") or {}
        return sum(v for k, v in st_.items() if k != "User") if st_ else None

    # CSV with everything
    fields = ["instance", "n", "m", "ref_primal", "ref_dual", "ref_proven_optimal", "lp_sl", "lp_st",
              "gap_closed_pct", "cuts", "rounds", "loop_time",
              "base_status", "base_time", "base_primal", "base_dual", "base_gap", "base_nodes",
              "st_status", "st_time", "st_primal", "st_dual", "st_gap", "st_nodes",
              "st_cut_mode", "st_cuts_given", "st_user_cuts_applied",
              "base_gurobi_cuts", "st_gurobi_cuts", "base_cut_stats", "st_cut_stats"]
    with open(os.path.join(out_dir, "results.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(fields)
        for d in rows:
            b, s, lp = d.get("base", {}), d.get("st", {}), d["loop"]
            w.writerow([d["instance"], d["n"], d["m"], d["ref_primal"], d["ref_dual"], d["ref_proven_optimal"],
                        lp["lp_sl"], lp["lp_st"], d["gap_closed_pct"], lp["cuts_final"], lp["rounds"],
                        lp["loop_time"],
                        b.get("status"), b.get("runtime"), b.get("primal"), b.get("dual"), b.get("gap"), b.get("nodes"),
                        s.get("status"), s.get("total_time"), s.get("primal"), s.get("dual"), s.get("gap"), s.get("nodes"),
                        s.get("cut_mode"), d.get("mip_cuts", lp["cuts_final"]), s.get("user_cuts_applied"),
                        gurobi_cuts(b), gurobi_cuts(s),
                        json.dumps(b.get("cut_stats")), json.dumps(s.get("cut_stats"))])

    # LaTeX table A: gap closed
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r"Instance & $|V|$ & $|E|$ & LP$_{\mathrm{SL}}$ & LP$_{\mathrm{ST}}$ & Reference & Gap closed (\%) & \#ST cuts \\",
             r"\midrule"]
    for d in rows:
        lp = d["loop"]
        refv = _fmt(d["ref_primal"]) + ("" if d["ref_proven_optimal"] else "$^{*}$")
        lines.append(f"{d['instance']} & {d['n']} & {d['m']} & {_fmt(lp['lp_sl'], 1)} & {_fmt(lp['lp_st'], 1)} & "
                     f"{refv} & {_fmt(d['gap_closed_pct'], 1)} & {lp['cuts_final']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"% * best known primal value (optimality not proven): gap closed is a lower bound"]
    with open(os.path.join(out_dir, "table_gap.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    # LaTeX table B: Gurobi with / without ST cuts
    def cell(x):
        if not x:
            return "-- & -- & --"
        t = _fmt(x.get("total_time", x.get("runtime")), 1) if x["status"] == "optimal" else "TL"
        return f"{t} & {_fmt(x.get('primal'))} & {_fmt(x.get('dual'), 1)}"
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r" & & \multicolumn{3}{c}{Gurobi} & \multicolumn{3}{c}{Gurobi + ST cuts} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
             r"Instance & \#ST cuts & time (s) & primal & dual & time (s) & primal & dual \\", r"\midrule"]
    for d in rows:
        if "base" not in d:
            continue
        lines.append(f"{d['instance']} & {used(d)} & {cell(d['base'])} & {cell(d['st'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"% TL = time limit reached; ST time includes the root cutting loop",
              r"% \#ST cuts: given to Gurobi; for user cuts shown as applications/given (Gurobi's count of applications, not distinct cuts)"]
    with open(os.path.join(out_dir, "table_gurobi.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    # console summary
    print(f"{'instance':10} {'gap%':>6} {'ST cuts':>11} | {'base':>10} {'primal':>9} {'dual':>11} | {'+ST':>10} {'primal':>9} {'dual':>11}")
    for d in rows:
        b, s = d.get("base"), d.get("st")
        def short(x):
            if not x:
                return f"{'--':>10} {'--':>9} {'--':>11}"
            t = f"{x.get('total_time', x['runtime']):.1f}s" if x["status"] == "optimal" else "TL"
            return f"{t:>10} {_fmt(x['primal']):>9} {_fmt(x['dual'], 1):>11}"
        print(f"{d['instance']:10} {_fmt(d['gap_closed_pct'], 1):>6} {used(d):>11} | {short(b)} | {short(s)}")
    print(f"tables written to {out_dir}")


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instances", default="upto15k",
                    help="'upto15k' (the 33 instances with <= 15,000 edges), 'all', 'pilot', or e.g. '20.5,25.13' or '30'")
    ap.add_argument("--out", default="bern_results/solve")
    ap.add_argument("--time-limit", type=float, default=3600.0, help="per MIP run, loop time included for the cut run")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--family", choices=("st", "flower", "ri"), default="st",
                    help="cut family of the root loop: spanning tree (|F| <= --max-F), flower or running intersection")
    ap.add_argument("--unstaged", action="store_true", help="ST with --max-F >= 3: no staged separation")
    ap.add_argument("--lengths", default="2,3", help="Berge-cycle lengths used for ST separation")
    ap.add_argument("--loop-time-limit", type=float, default=None,
                    help="cap on the root loop (default: none besides --time-limit, which the loop time counts against)")
    ap.add_argument("--max-rounds", type=int, default=10**9)
    ap.add_argument("--stall-rounds", type=int, default=10**9,
                    help="stop the loop if the bound barely moved over this many rounds (default: never, exact loop)")
    ap.add_argument("--max-cuts-per-round", type=int, default=None, help="default: max(2000, m//10)")
    ap.add_argument("--max-neighbors", type=int, default=None, help="heuristic cap per f (default: exact)")
    ap.add_argument("--max-F", type=int, default=2, choices=(2, 3, 4),
                    help="largest |F| in the spanning-tree family (2, 3 or 4)")
    ap.add_argument("--max-middles", type=int, default=None,
                    help="heuristic cap on middle edges per f for |F| = 3 (default: exact)")
    ap.add_argument("--cut-mode", choices=("constraint", "user"), default="user",
                    help="cuts as model constraints or as Gurobi user cuts (Lazy=-1)")
    ap.add_argument("--keep-cuts", type=float, default=1.0,
                    help="fraction of final cuts (largest duals first) given to the MIP")
    ap.add_argument("--reuse-base", default=None,
                    help="results dir of an earlier run whose baseline (same time limit/threads) is reused")
    ap.add_argument("--skip-mip", action="store_true", help="only the gap experiment")
    ap.add_argument("--verify", action="store_true", help="brute-force validity check of cuts (n <= 24)")
    ap.add_argument("--force", action="store_true", help="recompute instances already done")
    ap.add_argument("--tables-only", action="store_true")
    args = ap.parse_args()
    args.lengths = tuple(int(x) for x in args.lengths.split(","))

    os.makedirs(args.out, exist_ok=True)
    if not args.tables_only:
        refs = bi.load_references()
        for n, r in select_instances(args.instances):
            path = os.path.join(args.out, f"{bi.short_name(n, r)}.json")
            if os.path.exists(path) and not args.force:
                print(f"skip {bi.short_name(n, r)} (done)")
                continue
            res = run_instance(n, r, args, refs)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(res, fh, indent=1)
            os.replace(tmp, path)
    make_tables(args.out)


if __name__ == "__main__":
    main()
