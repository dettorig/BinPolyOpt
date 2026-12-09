"""
Timing of STAGED ST |F| <= 4 loops (the |F| = 4 separator is only called once |F| <= 3 finds nothing),
alone and on top of flower / running intersection. Each (instance, relaxation) runs in a subprocess
that is killed after a hard wall-clock limit. Results: bern_results/timing_F4_staged/<inst>_<rel>.json

  python timing_F4_staged.py 30.15 35.18 40.20
"""
import json
import os
import subprocess
import sys
import time

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bern_results", "timing_F4_staged")
HARD_LIMIT = 3600
RELAXATIONS = {"ST4": "st", "flower+ST4": ("flower", "st"), "RI+ST4": ("ri", "st")}


def run_one(spec, rel):
    import bern_instances as bi
    import st_separation as ss
    n, r = map(int, spec.split("."))
    inst = bi.load_instance(n, r)
    loop = ss.root_cutting_loop(inst, threads=6, family=RELAXATIONS[rel], max_F=4, staged=True,
                                time_limit=1e12, max_rounds=10**6, stall_rounds=10**9)
    kept = {}
    for c in loop["cuts"]:
        k = c.get("family", f"st|F|={len(c['F'])}")
        kept[k] = kept.get(k, 0) + 1
    last = loop["history"][-1]
    res = dict(instance=inst.name, m=inst.m, relaxation=rel, lp_sl=loop["lp_sl"], lp=loop["lp_st"],
               stop=loop["stop_reason"], rounds=loop["rounds"], kept=kept, loop_time=loop["loop_time"],
               sep_time=loop["sep_time"], final_round_sep_time=last["sep_time"], history=loop["history"])
    with open(os.path.join(OUT, f"{inst.name}_{rel}.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"[{time.strftime('%H:%M:%S')}] {inst.name} (m={inst.m}) {rel:10s}: LP={loop['lp_st']:.4f} "
          f"stop={loop['stop_reason']} rounds={loop['rounds']} kept={kept} loop={loop['loop_time']:.0f}s "
          f"(sep {loop['sep_time']:.0f}s, last round incl. |F|=4 check {last['sep_time']:.0f}s)", flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "--one":
        run_one(sys.argv[2], sys.argv[3])
        sys.exit(0)
    for spec in sys.argv[1:]:
        for rel in RELAXATIONS:
            name = "bern" + spec
            if os.path.exists(os.path.join(OUT, f"{name}_{rel}.json")):
                continue
            t = time.perf_counter()
            try:
                subprocess.run([sys.executable, "-u", os.path.abspath(__file__), "--one", spec, rel],
                               timeout=HARD_LIMIT, check=True)
            except subprocess.TimeoutExpired:
                with open(os.path.join(OUT, f"{name}_{rel}.json"), "w") as fh:
                    json.dump(dict(instance=name, relaxation=rel, stop="killed_after_hard_limit",
                                   wall=time.perf_counter() - t), fh, indent=1)
                print(f"[{time.strftime('%H:%M:%S')}] {name} {rel:10s}: KILLED after {HARD_LIMIT} s", flush=True)
