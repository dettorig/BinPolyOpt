"""
Bernasconi instances: why do all families give the same bound?

Hypothesis: the bound is already reached by the ST inequalities with |F| = 1, i.e. F = {e} with
|f ∩ e| >= 2,
    z_e + sum_{v in f \\ e} z_v - z_f <= |f \\ e|,
which are also flower and RI inequalities with one neighbour (common to all families).

Check: root loop with ONLY these inequalities (lengths=(2,): H = {f, e}), exact, to the fixpoint, same
settings as the published gap runs (gap_bernasconi.py: 6 threads, tol 1e-5, <= 3 cuts per f). Compare
its bound with the published ST2 and flower bounds (bern_results/gap/*.json). Output in this folder:
test_bern_F1.json (or test_bern_F1_m<min-m>.json with --min-m).

Result (17/12/2026): same bound as ST2 and flower on all 31 instances with m <= 15,000 where SL is not
optimal (max |LP difference| 1.2e-8); the article uses it in the Bernasconi appendix.
  python bern_results/f1_check/test_bern_F1.py --repo . --max-m 6000                  (23 instances)
  python bern_results/f1_check/test_bern_F1.py --repo . --min-m 6001 --max-m 20000    (8 + bern40.40)
"""
import argparse
import json
import os
import sys
import time


def gap_closed(lp, sl, ref):
    """
    Percent of the SL gap closed, 100 (lp - sl) / (ref - sl) (minimization).
    Example: gap_closed(-90.0, -100.0, -80.0) -> 50.0.
    """
    return 100.0 * (lp - sl) / (ref - sl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--max-m", type=int, default=6000, help="only instances with at most this many edges")
    ap.add_argument("--min-m", type=int, default=0, help="only instances with at least this many edges")
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, args.repo)
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    import bern_instances as bi
    import st_separation as ss

    refs = bi.load_references()
    gdir = os.path.join(args.repo, "bern_results", "gap")
    pubs = [json.load(open(os.path.join(gdir, f), encoding="utf-8")) for f in os.listdir(gdir)
            if f.endswith(".json")]
    pubs = sorted((d for d in pubs if args.min_m <= d["m"] <= args.max_m and d["runs"].get("ST2", {}).get("gap_closed") is not None
                   and "flower" in d["runs"]), key=lambda d: d["m"])
    suffix = "" if args.min_m == 0 else f"_m{args.min_m}"          # e.g. test_bern_F1_m6001.json
    out, rows = os.path.join(here, f"test_bern_F1{suffix}.json"), []
    print(f"{'instance':11s} {'m':>6s} {'F1 gap':>8s} {'ST2 gap':>8s} {'FL gap':>8s} {'F1-ST2 (abs LP)':>16s} "
          f"{'rounds':>6s} {'loop s':>7s}", flush=True)
    for d in pubs:
        n, r = map(int, d["instance"][4:].split("."))
        inst = bi.load_instance(n, r, refs)
        t = time.perf_counter()
        loop = ss.root_cutting_loop(inst, threads=args.threads, family="st", lengths=(2,), max_F=2,
                                    staged=True, time_limit=float("inf"), max_rounds=10**9, stall_rounds=10**9)
        assert loop["stop_reason"] == "no_violated_cut"
        assert abs(loop["lp_sl"] - d["lp_sl"]) <= 1e-6 * max(1.0, abs(d["lp_sl"])), "different instance"
        g = gap_closed(loop["lp_st"], d["lp_sl"], d["ref_primal"])
        row = dict(instance=d["instance"], n=d["n"], m=d["m"], lp_F1=loop["lp_st"], lp_ST2=d["runs"]["ST2"]["lp"],
                   lp_flower=d["runs"]["flower"]["lp"], gap_F1=g, gap_ST2=d["runs"]["ST2"]["gap_closed"],
                   gap_flower=d["runs"]["flower"]["gap_closed"], rounds=loop["rounds"], cuts=len(loop["cuts"]),
                   loop_time=time.perf_counter() - t)
        rows.append(row)
        print(f"{row['instance']:11s} {row['m']:6d} {g:8.3f} {row['gap_ST2']:8.3f} {row['gap_flower']:8.3f} "
              f"{row['lp_F1'] - row['lp_ST2']:16.2e} {row['rounds']:6d} {row['loop_time']:7.1f}", flush=True)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=1)
    same = sum(abs(x["lp_F1"] - x["lp_ST2"]) <= 1e-6 * max(1.0, abs(x["lp_ST2"])) for x in rows)
    print(f"F1 bound = ST2 bound (rel. tol 1e-6) on {same}/{len(rows)} instances; saved {out}", flush=True)


if __name__ == "__main__":
    main()
