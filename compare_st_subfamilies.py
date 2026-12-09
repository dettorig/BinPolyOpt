"""
Which part of the ST family closes the gap? Exact cutting loops (to the fixpoint) with
  ST |F| = 1 only (2-cycles), ST |F| = 2 only (3-cycles), ST |F| <= 2, flower, running intersection.

  python compare_st_subfamilies.py 20.5 20.10 25.6 30.4 30.8 35.4
"""
import sys
import time

import bern_instances as bi
import st_separation as ss

RUNS = [("ST |F|=1", dict(family="st", lengths=(2,))), ("ST |F|=2", dict(family="st", lengths=(3,))),
        ("ST |F|<=2", dict(family="st", lengths=(2, 3))), ("flower", dict(family="flower")),
        ("RI", dict(family="ri"))]

if __name__ == "__main__":
    threads = 2
    for spec in sys.argv[1:]:
        n, r = map(int, spec.split("."))
        inst = bi.load_instance(n, r)
        ref = inst.ref.get("best_primal")
        print(f"{inst.name} (m={inst.m}, reference {ref})", flush=True)
        for name, kw in RUNS:
            t = time.perf_counter()
            loop = ss.root_cutting_loop(inst, threads=threads, time_limit=1e12, max_rounds=10**6,
                                        stall_rounds=10**9, **kw)
            sl, lp = loop["lp_sl"], loop["lp_st"]
            gap = 100 * (lp - sl) / (ref - sl) if ref is not None and ref - sl > 1e-9 else float("nan")
            print(f"   {name:10s} LP={lp:14.4f}  gap closed={gap:6.2f}%  stop={loop['stop_reason']}  "
                  f"kept={len(loop['cuts'])}  {time.perf_counter() - t:.1f}s", flush=True)
