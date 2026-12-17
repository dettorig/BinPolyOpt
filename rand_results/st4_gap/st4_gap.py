"""
ST4 gap-only check: how much do spanning-tree inequalities with |F| <= 4 add to |F| <= 3, and at what cost?

One ST |F| <= 4 root loop (no Gurobi) on rep 0 of each of the 5 Set L sizes, with the repository code
(staged |F| <= 2, 3, 4; tol 1e-5; <= 3 cuts per f, <= max(2000, m/10) per round; 5 threads; |F| = 3 and
|F| = 4 stages with the attachment bound). The loop stops at the fixpoint or after --cap seconds (checked
between rounds). Compared with the published ST3 gap on the same instance (rand_results/gap_large).

Output here: st4_<instance>.json (resumable per instance) and summary.txt.
  python rand_results/st4_gap/st4_gap.py --cap 1800         (run from the repository root)
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)


def stamp():
    """Current time as 'dd/mm HH:MM:SS', for log lines. Example: stamp() -> '16/12 21:04:11'."""
    return time.strftime("%d/%m %H:%M:%S")


def gap_closed(lp, lp_sl, opt):
    """
    Percent of the SL gap closed: 100 (lp - lp_sl) / (opt - lp_sl) (minimization).
    Example: gap_closed(-90.0, -100.0, -80.0) -> 50.0 (the bound -90 is halfway from SL -100 to opt -80).
    """
    return 100.0 * (lp - lp_sl) / (opt - lp_sl)


def run_one(n, m, rep, cap, threads):
    """
    ST |F| <= 4 loop on instance rand<n>.<m>.<rep>, stopped at the fixpoint or after `cap` seconds.
    Example: run_one(40, 1250, 0, 1800.0, 5) -> dict with gap_closed 83.472 and gap_ST3 83.467 (test 16/12).
    n, m: vertices and edges of the random instance; rep: repetition (seed offset); cap: loop time cap in
    seconds; threads: Gurobi threads for the LPs.
    """
    import random_instances as rg
    import st_separation as ss
    from solve_random import GEN
    inst = rg.generate(n, m, rep, **GEN)
    pub = json.load(open(os.path.join(REPO, "rand_results", "gap_large", f"{inst.name}.json"), encoding="utf-8"))
    print(f"[{stamp()}] {inst.name}: ST4 loop, cap {cap:.0f}s; published ST3 {pub['runs']['ST3']['gap_closed']:.3f}% "
          f"(loop {pub['runs']['ST3']['loop_time']:.0f}s)", flush=True)
    loop = ss.root_cutting_loop(inst, threads=threads, family="st", max_F=4, staged=True,
                                time_limit=cap, max_rounds=10**9, stall_rounds=10**9, verbose=True)
    assert abs(loop["lp_sl"] - pub["lp_sl"]) <= 1e-6 * max(1.0, abs(pub["lp_sl"])), "different instance"
    g = lambda lp: gap_closed(lp, pub["lp_sl"], pub["opt"])
    hist = loop["history"]
    res = dict(instance=inst.name, n=n, m=m, rep=rep, cap=cap, stop=loop["stop_reason"], rounds=loop["rounds"],
               lp=loop["lp_st"], gap_closed=g(loop["lp_st"]),
               gap_ST3=pub["runs"]["ST3"]["gap_closed"], gap_RI_ST3=pub["runs"]["RI+ST3"]["gap_closed"],
               loop_time=loop["loop_time"], sep_time=loop["sep_time"],
               # stage index s in the loop history = |F| <= s + 2 found the cuts of that round (a round's
               # sep_time includes the earlier stages that found nothing); "final" = last round, nothing found
               sep_time_by_stage={f"|F|<={s + 2}": sum(h["sep_time"] for h in hist if h["stage"] == s) for s in (0, 1, 2)}
               | {"final": sum(h["sep_time"] for h in hist[1:] if h["stage"] is None)},
               rounds_by_stage={f"|F|<={s + 2}": sum(h["stage"] == s for h in hist) for s in (0, 1, 2)},
               cuts_kept_by_F={k: sum(len(c["F"]) == k for c in loop["cuts"]) for k in (1, 2, 3, 4)},
               history=[dict(round=h["round"], bound=h["bound"], gap=g(h["bound"]), stage=h["stage"],
                             added=h["added"], sep_time=h["sep_time"], max_viol=h["max_viol"]) for h in hist])
    print(f"[{stamp()}] {inst.name}: stop {res['stop']}, gap {res['gap_closed']:.3f}% (ST3 {res['gap_ST3']:.3f}%), "
          f"loop {res['loop_time']:.0f}s, kept by |F| {res['cuts_kept_by_F']}", flush=True)
    return res


def summary():
    """Write summary.txt from the st4_*.json here, with the ST3 loop time of the solve experiment (rand_results/solve)."""
    rows = sorted((json.load(open(os.path.join(HERE, f), encoding="utf-8"))
                   for f in os.listdir(HERE) if f.startswith("st4_") and f.endswith(".json")),
                  key=lambda d: (d["n"], d["m"]))
    lines = ["ST4 gap-only check, rep 0 of each size (gaps in % of the SL gap closed; times in s)",
             f"{'instance':16s} {'stop':16s} {'ST3':>8s} {'ST4':>8s} {'ST4-ST3':>8s} {'RI+ST3':>8s} "
             f"{'ST4 loop':>9s} {'ST3 loop':>9s}  kept |F|=4"]
    for d in rows:
        t3 = json.load(open(os.path.join(REPO, "rand_results", "solve", f"{d['instance']}.json"),
                            encoding="utf-8"))["runs"]["ST3"]["loop_time"]
        kept4 = d["cuts_kept_by_F"].get("4", d["cuts_kept_by_F"].get(4))     # JSON turns int keys into str
        lines.append(f"{d['instance']:16s} {d['stop']:16s} {d['gap_ST3']:8.3f} {d['gap_closed']:8.3f} "
                     f"{d['gap_closed'] - d['gap_ST3']:8.3f} {d['gap_RI_ST3']:8.3f} {d['loop_time']:9.0f} "
                     f"{t3:9.0f}  {kept4}")
    with open(os.path.join(HERE, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cap", type=float, default=1800.0, help="loop time cap per instance, seconds")
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    if not args.summary_only:
        import psutil
        p = psutil.Process()
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
        ncpu = psutil.cpu_count()
        if ncpu and ncpu > 2:
            p.cpu_affinity(list(range(ncpu - ncpu // psutil.cpu_count(logical=False))))   # as solve_random.py
        from solve_random import SIZES
        for n, m in SIZES:
            path = os.path.join(HERE, f"st4_rand{n}.{m}.0.json")
            if os.path.exists(path):
                continue
            res = run_one(n, m, 0, args.cap, args.threads)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(res, fh, indent=1)
    summary()
