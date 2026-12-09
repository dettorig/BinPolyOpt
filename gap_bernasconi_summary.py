"""
Summary statistics of the gap experiment on the Bernasconi instances (gap_bernasconi.py, results in
bern_results/gap): only instances with all relaxations complete.

For every instance: gap closed per relaxation, the largest difference between the relaxations'
bounds (relative to the gap), loop time, rounds and cuts kept per relaxation; then aggregates.
Writes <out>/summary_gap_bernasconi.csv, table_gap_summary.tex, table_time_summary.tex.

  python gap_bernasconi_summary.py --out bern_results/gap
"""
import argparse
import csv
import json
import os
import statistics as stats

import bern_instances as bi
from gap_bernasconi import RELAXATIONS

NAMES = [x[0] for x in RELAXATIONS]


def load(out):
    rows, skipped = [], []
    for n, r in bi.INSTANCES:
        p = os.path.join(out, f"{bi.short_name(n, r)}.json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p, encoding="utf-8"))
        if all(x in d["runs"] for x in NAMES):
            rows.append(d)
        else:
            skipped.append(d["instance"])
    return sorted(rows, key=lambda d: d["m"]), skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bern_results/gap")
    args = ap.parse_args()
    rows, skipped = load(args.out)
    print(f"{len(rows)} complete instances; skipped (incomplete): {skipped}")

    bad = [(d["instance"], x) for d in rows for x in NAMES if d["runs"][x]["stop"] != "no_violated_cut"]
    print(f"loops not at the fixpoint: {bad if bad else 'none'}")

    out_rows = []
    for d in rows:
        lps = [d["runs"][x]["lp"] for x in NAMES]
        gap_abs = (d["ref_primal"] - d["lp_sl"]) if d["ref_primal"] is not None else None
        spread = max(lps) - min(lps)
        rel_spread = spread / gap_abs if gap_abs and gap_abs > 1e-9 else 0.0
        row = dict(instance=d["instance"], n=d["n"], m=d["m"], ref=d["ref_primal"],
                   proven=d["ref_proven_optimal"], lp_sl=d["lp_sl"], lp_common=lps[0],
                   gap_closed=d["runs"]["ST2"]["gap_closed"], max_bound_diff=spread, max_diff_pct_of_gap=100 * rel_spread)
        for x in NAMES:
            rr = d["runs"][x]
            row[f"{x}_time"] = rr["loop_time"]
            row[f"{x}_rounds"] = rr["rounds"]
            row[f"{x}_kept"] = sum(rr["kept"].values())
            row[f"{x}_kept_detail"] = json.dumps(rr["kept"])
        out_rows.append(row)

    with open(os.path.join(args.out, "summary_gap_bernasconi.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)

    # ---- console summary
    gaps = [r["gap_closed"] for r in out_rows if r["gap_closed"] is not None]
    print(f"\ngap closed (identical for all relaxations): min {min(gaps):.3f}%  median {stats.median(gaps):.3f}%  "
          f"max {max(gaps):.3f}%  ({len(gaps)} instances with a gap; "
          f"{len(out_rows) - len(gaps)} without: {[r['instance'] for r in out_rows if r['gap_closed'] is None]})")
    print(f"largest difference between any two relaxations: "
          f"{max(r['max_diff_pct_of_gap'] for r in out_rows):.2e} % of the gap "
          f"(absolute {max(r['max_bound_diff'] for r in out_rows):.2e})")
    print(f"reference proven optimal on {sum(1 for r in out_rows if r['proven'])}/{len(out_rows)} instances")
    print("\nper relaxation (over all instances):")
    print(f"  {'relaxation':11s} {'total time':>11s} {'median':>8s} {'max':>9s} {'rounds med':>10s} "
          f"{'cuts kept total':>15s}  kept |F|>=3")
    for x in NAMES:
        t = [r[f"{x}_time"] for r in out_rows]
        ro = [r[f"{x}_rounds"] for r in out_rows]
        k = [r[f"{x}_kept"] for r in out_rows]
        big = sum(json.loads(r[f"{x}_kept_detail"]).get(k_, 0) for r in out_rows for k_ in ("st|F|=3", "st|F|=4"))
        print(f"  {x:11s} {sum(t) / 3600:9.2f} h {stats.median(t):7.1f}s {max(t):8.0f}s {stats.median(ro):10.0f} "
              f"{sum(k):15d}  {big}")
    st_only_in_combined = sum(json.loads(r[f"{x}_kept_detail"]).get(k_, 0) for r in out_rows
                              for x in ("flower+ST4", "RI+ST4") for k_ in ("st|F|=1", "st|F|=2", "st|F|=3", "st|F|=4"))
    print(f"\nST cuts kept in flower+ST4 / RI+ST4 runs (ST cuts added on top of flower/RI): {st_only_in_combined}")
    same_cuts = all(r["ST2_kept_detail"] == r["ST3_kept_detail"] == r["ST4_kept_detail"] and
                    r["ST2_rounds"] == r["ST3_rounds"] == r["ST4_rounds"] for r in out_rows)
    print(f"ST2, ST3, ST4 keep identical cut counts and rounds on every instance: {same_cuts}")

    # ---- LaTeX: gap table
    f = lambda v, nd=1: "--" if v is None else f"{v:,.{nd}f}".replace(",", "\\,")
    L = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r"Instance & $|V|$ & $|E|$ & LP$_{\mathrm{SL}}$ & LP (all relaxations) & Reference & Gap closed (\%) \\",
         r"\midrule"]
    for r in out_rows:
        ref = f(r["ref"], 0) + ("" if r["proven"] else "$^{*}$")
        L.append(f"{r['instance']} & {r['n']} & {r['m']} & {f(r['lp_sl'])} & {f(r['lp_common'])} & {ref} & "
                 f"{f(r['gap_closed'], 2)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"% All relaxations (ST |F|<=2,3,4; flower; flower+ST4; RI; RI+ST4) give the same bound on every instance.",
          r"% * reference = best known primal value, optimality not proven: gap closed is a lower bound."]
    open(os.path.join(args.out, "table_gap_summary.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")

    # ---- LaTeX: time table
    L = [r"\begin{tabular}{lr" + "r" * len(NAMES) + "}", r"\toprule",
         r" & & \multicolumn{" + str(len(NAMES)) + r"}{c}{Cutting-loop time (s)} \\",
         r"\cmidrule(lr){3-" + str(2 + len(NAMES)) + "}",
         "Instance & $|E|$ & " + " & ".join(NAMES) + r" \\", r"\midrule"]
    for r in out_rows:
        L.append(f"{r['instance']} & {r['m']} & " + " & ".join(f(r[f'{x}_time'], 0) for x in NAMES) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(args.out, "table_time_summary.tex"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"\nwritten: summary_gap_bernasconi.csv, table_gap_summary.tex, table_time_summary.tex in {args.out}")


if __name__ == "__main__":
    main()
