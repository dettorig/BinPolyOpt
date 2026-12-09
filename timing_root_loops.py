"""
Timing of the root cutting loop for the relaxations of the gap experiment on a few Bernasconi instances:
ST |F| <= 2, ST |F| <= 3 (staged), flower, running intersection. Each loop runs to its fixpoint,
with a safety cap per loop (checked between rounds). One JSON per (instance, relaxation), resumable.

  python timing_root_loops.py 30.15 35.18 40.20
"""
import json
import os
import sys
import time

import bern_instances as bi
import st_separation as ss

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bern_results", "timing_root_loops")
CAP = 1800.0
RELAXATIONS = [("st2", dict(family="st", max_F=2)), ("st3", dict(family="st", max_F=3, staged=True)),
               ("flower", dict(family="flower")), ("ri", dict(family="ri"))]

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for spec in sys.argv[1:]:
        n, r = map(int, spec.split("."))
        inst = bi.load_instance(n, r)
        for name, kw in RELAXATIONS:
            path = os.path.join(OUT, f"{inst.name}_{name}.json")
            if os.path.exists(path):
                continue
            t = time.perf_counter()
            loop = ss.root_cutting_loop(inst, threads=6, time_limit=CAP, max_rounds=10**6, stall_rounds=10**9, **kw)
            kept = {}
            for c in loop["cuts"]:
                kept[len(c["F"])] = kept.get(len(c["F"]), 0) + 1
            res = dict(instance=inst.name, m=inst.m, relaxation=name, lp_sl=loop["lp_sl"], lp=loop["lp_st"],
                       stop=loop["stop_reason"], rounds=loop["rounds"], generated=loop["cuts_generated"],
                       kept_by_size=kept, loop_time=loop["loop_time"], sep_time=loop["sep_time"],
                       wall=time.perf_counter() - t, history=loop["history"])
            with open(path, "w") as fh:
                json.dump(res, fh, indent=1)
            print(f"[{time.strftime('%H:%M:%S')}] {inst.name} (m={inst.m}) {name:6s}: LP={loop['lp_st']:.4f} "
                  f"(SL {loop['lp_sl']:.4f}) stop={loop['stop_reason']} rounds={loop['rounds']} kept={kept} "
                  f"loop={loop['loop_time']:.0f}s (sep {loop['sep_time']:.0f}s)", flush=True)
