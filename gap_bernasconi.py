"""
Gap experiment on the Bernasconi instances: root integrality gap closed by the standard
linearization strengthened with
  ST2         spanning-tree inequalities, |F| <= 2
  ST3         spanning-tree inequalities, |F| <= 3   (staged: larger |F| only when smaller find nothing)
  ST4         spanning-tree inequalities, |F| <= 4   (staged)
  flower      flower inequalities                    (Del Pia-Khajavirad-Sahinidis 2020, eq. (6))
  flower+ST4  flower relaxation, then ST |F| <= 4 on top (flower separator first)
  RI          running intersection inequalities      (DKS 2020, eq. (5))
  RI+ST4      running intersection relaxation, then ST |F| <= 4 on top
Every cutting loop runs WITHOUT time limit until no inequality of its family is violated, so each
bound is the exact LP bound of that relaxation (stop reason recorded and checked).
Gap closed = (LP - LP_SL) / (reference - LP_SL), reference = best known primal value (POLIP /
MINLPLib); when optimality of the reference is not proven, the gap closed is a lower bound.

Results: one JSON per instance in <out>/ (resumable: finished relaxations are skipped),
results.csv and table_gap_bernasconi.tex.

  python gap_bernasconi.py --max-m 20000 --out bern_results/gap          # smallest instances first
  python gap_bernasconi.py --tables-only --out bern_results/gap
"""
import argparse
import csv
import json
import os
import time

import bern_instances as bi
import st_separation as ss

RELAXATIONS = [  # name, family, max_F
    ("ST2", "st", 2), ("ST3", "st", 3), ("ST4", "st", 4),
    ("flower", "flower", 2), ("flower+ST4", ("flower", "st"), 4),
    ("RI", "ri", 2), ("RI+ST4", ("ri", "st"), 4),
]


def gap_closed(lp, sl, ref):
    return 100.0 * (lp - sl) / (ref - sl) if ref is not None and ref - sl > 1e-9 else None


def save_json(obj, path, attempts=40):
    """Write via a temporary file; retry the rename while another program (editor, indexer,
    antivirus) briefly holds the target open, which Windows reports as PermissionError."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1)
    for k in range(attempts):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if k == attempts - 1:
                raise
            time.sleep(0.5)


def run_instance(inst, path, threads):
    ref = inst.ref
    res = (json.load(open(path, encoding="utf-8")) if os.path.exists(path) else
           dict(instance=inst.name, n=inst.n, m=inst.m, ref_primal=ref.get("best_primal"),
                ref_proven_optimal=ref.get("proven_optimal"), runs={}))
    for name, fam, max_F in RELAXATIONS:
        if name in res["runs"]:
            continue
        loop = ss.root_cutting_loop(inst, threads=threads, family=fam, max_F=max_F, staged=True,
                                    time_limit=float("inf"), max_rounds=10**9, stall_rounds=10**9)
        kept = {}
        for c in loop["cuts"]:
            k = c.get("family", f"st|F|={len(c['F'])}")
            kept[k] = kept.get(k, 0) + 1
        res["lp_sl"] = loop["lp_sl"]
        res["runs"][name] = dict(lp=loop["lp_st"], gap_closed=gap_closed(loop["lp_st"], loop["lp_sl"],
                                                                          res["ref_primal"]),
                                 stop=loop["stop_reason"], rounds=loop["rounds"],
                                 cuts_generated=loop["cuts_generated"], kept=kept,
                                 loop_time=loop["loop_time"], sep_time=loop["sep_time"],
                                 final_check_time=loop["history"][-1]["sep_time"],
                                 history=loop["history"])
        save_json(res, path)
        g = res["runs"][name]["gap_closed"]
        print(f"[{time.strftime('%d/%m %H:%M:%S')}]   {name:10s} LP={loop['lp_st']:16.4f} "
              f"gap closed={'n/a' if g is None else f'{g:7.3f}%'} stop={loop['stop_reason']} "
              f"rounds={loop['rounds']} kept={kept} loop={loop['loop_time']:.0f}s", flush=True)
        assert loop["stop_reason"] == "no_violated_cut", "loop did not reach the fixpoint"
    return res


def make_tables(out):
    rows = []
    for n, r in bi.INSTANCES:
        p = os.path.join(out, f"{bi.short_name(n, r)}.json")
        if os.path.exists(p):
            rows.append(json.load(open(p, encoding="utf-8")))
    if not rows:
        print("no results")
        return
    names = [x[0] for x in RELAXATIONS]
    with open(os.path.join(out, "results.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["instance", "n", "m", "ref_primal", "ref_proven_optimal", "lp_sl"]
                   + [f"{x}_{k}" for x in names for k in ("lp", "gap_closed", "loop_time", "stop")])
        for d in rows:
            line = [d["instance"], d["n"], d["m"], d["ref_primal"], d["ref_proven_optimal"], d.get("lp_sl")]
            for x in names:
                rr = d["runs"].get(x, {})
                line += [rr.get("lp"), rr.get("gap_closed"), rr.get("loop_time"), rr.get("stop")]
            w.writerow(line)
    f = lambda v, nd=1: "--" if v is None else f"{v:.{nd}f}"
    lines = [r"\begin{tabular}{lrr" + "r" * len(names) + "}", r"\toprule",
             r" & & & \multicolumn{" + str(len(names)) + r"}{c}{Gap closed (\%)} \\",
             r"\cmidrule(lr){4-" + str(3 + len(names)) + "}",
             "Instance & $|E|$ & Reference & " + " & ".join(n.replace("+", "+") for n in names) + r" \\",
             r"\midrule"]
    for d in rows:
        refv = f(d["ref_primal"], 0) + ("" if d["ref_proven_optimal"] else "$^{*}$")
        cells = [f(d["runs"].get(x, {}).get("gap_closed"), 2) for x in names]
        lines.append(f"{d['instance']} & {d['m']} & {refv} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"% * reference = best known primal value, optimality not proven: gap closed is a lower bound"]
    with open(os.path.join(out, "table_gap_bernasconi.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"{len(rows)} instances, tables written to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="bern_results/gap")
    ap.add_argument("--max-m", type=int, default=20000, help="only instances with at most this many edges")
    ap.add_argument("--instances", default=None, help="optional explicit list, e.g. 20.5,25.6")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--tables-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if not args.tables_only:
        refs = bi.load_references()
        specs = ([tuple(map(int, s.split("."))) for s in args.instances.split(",")] if args.instances
                 else list(bi.INSTANCES))
        insts = [bi.load_instance(n, r, refs) for n, r in specs]
        insts = sorted((i for i in insts if i.m <= args.max_m), key=lambda i: i.m)
        print(f"{len(insts)} instances: " + ", ".join(i.name for i in insts), flush=True)
        for inst in insts:
            print(f"[{time.strftime('%d/%m %H:%M:%S')}] {inst.name} (n={inst.n}, m={inst.m}, "
                  f"reference {inst.ref.get('best_primal')})", flush=True)
            run_instance(inst, os.path.join(args.out, f"{inst.name}.json"), args.threads)
            make_tables(args.out)
    make_tables(args.out)
