"""
Starting from the flower (or running intersection) relaxation, do spanning-tree inequalities close
more of the integrality gap?

For each instance, exact cutting loops (to the fixpoint, 1 h safety cap per loop):
  flower         SL + flower inequalities
  flower+ST      SL + flower + ST (|F| <= 2): the flower separator runs first, ST only when no flower
                 inequality is violated; stops when neither finds a violated cut
  RI, RI+ST      the same with running intersection inequalities
  ST             SL + ST (|F| <= 2), for reference
Gap closed = (LP - LP_SL) / (reference - LP_SL). One JSON per instance in bern_results/flower_ri_plus_st/.

  python compare_with_st.py 20.5 20.10 25.6 25.13 30.4 30.8 35.4 40.5
"""
import json
import os
import sys
import time

import bern_instances as bi
import st_separation as ss

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bern_results", "flower_ri_plus_st")
CAP = 3600.0
RUNS = [("flower", "flower", 2), ("flower+ST", ("flower", "st"), 2), ("RI", "ri", 2), ("RI+ST", ("ri", "st"), 2),
        ("ST", "st", 2),
        ("flower+ST3", ("flower", "st"), 3), ("RI+ST3", ("ri", "st"), 3), ("ST3", "st", 3)]   # ST |F| <= 3, staged


def gap(lp, sl, ref):
    return 100.0 * (lp - sl) / (ref - sl) if ref is not None and ref - sl > 1e-9 else None


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    threads = int(os.environ.get("THREADS", 6))
    for spec in sys.argv[1:]:
        n, r = map(int, spec.split("."))
        inst = bi.load_instance(n, r)
        ref = inst.ref.get("best_primal")
        path = os.path.join(OUT, f"{inst.name}.json")
        res = json.load(open(path)) if os.path.exists(path) else dict(instance=inst.name, m=inst.m, ref=ref, runs={})
        print(f"[{time.strftime('%H:%M:%S')}] {inst.name} (m={inst.m}, reference {ref})", flush=True)
        for name, fam, max_F in RUNS:
            if name in res["runs"]:
                continue
            loop = ss.root_cutting_loop(inst, threads=threads, family=fam, max_F=max_F, time_limit=CAP,
                                        max_rounds=10**6, stall_rounds=10**9)
            if loop["cuts"] and inst.n <= 24:
                nv, _ = ss.verify_cuts_bruteforce(inst, loop["cuts"])
                assert nv == 0, "invalid cut kept"
            by_family = {}
            for c in loop["cuts"]:
                k = c.get("family", f"st|F|={len(c['F'])}")
                by_family[k] = by_family.get(k, 0) + 1
            res["lp_sl"] = loop["lp_sl"]
            res["runs"][name] = dict(lp=loop["lp_st"], gap_closed=gap(loop["lp_st"], loop["lp_sl"], ref),
                                     stop=loop["stop_reason"], rounds=loop["rounds"], kept=by_family,
                                     loop_time=loop["loop_time"], sep_time=loop["sep_time"])
            with open(path, "w") as fh:
                json.dump(res, fh, indent=1)
            g = res["runs"][name]["gap_closed"]
            print(f"   {name:10s} LP={loop['lp_st']:14.4f}  gap closed={'n/a' if g is None else f'{g:6.2f}%'}  "
                  f"stop={loop['stop_reason']}  kept={by_family}  {loop['loop_time']:.1f}s", flush=True)
        runs = res["runs"]
        if all(k in runs for k in ("flower", "flower+ST", "RI", "RI+ST")):
            sc = abs(res["lp_sl"]) * 1e-7 + 1e-7
            print(f"   => ST on top of flower: {runs['flower+ST']['lp'] - runs['flower']['lp']:+.4f}  "
                  f"({'improves' if runs['flower+ST']['lp'] > runs['flower']['lp'] + sc else 'no change'});  "
                  f"ST on top of RI: {runs['RI+ST']['lp'] - runs['RI']['lp']:+.4f}  "
                  f"({'improves' if runs['RI+ST']['lp'] > runs['RI']['lp'] + sc else 'no change'})", flush=True)
        if all(k in runs for k in ("flower", "flower+ST3", "RI", "RI+ST3")):
            print(f"   => ST |F|<=3 on top of flower: {runs['flower+ST3']['lp'] - runs['flower']['lp']:+.4f};  "
                  f"on top of RI: {runs['RI+ST3']['lp'] - runs['RI']['lp']:+.4f};  "
                  f"ST3 - ST2 alone: {runs['ST3']['lp'] - runs['ST']['lp']:+.4f}", flush=True)
