"""Verify the prospective run and generate its paper table."""
import argparse
import json
from pathlib import Path

import numpy as np

from .provenance import ROOT, sha256
from .width_study import PER_GROUP, REPEATS, TARGET, WIDTHS

METHODS = [*WIDTHS, "selected", "pilot_width"]


def summarize(folder):
    files = json.loads((folder/"completion.json").read_text())["files"]
    expected = {f"{g}_{i}.json" for g in range(3) for i in range(PER_GROUP)}
    if set(files) != expected | {"manifest.json"}:
        raise ValueError("Missing or extra portfolio")
    profiles = []
    for name, digest in sorted(files.items()):
        if sha256(folder/name) != digest:
            raise ValueError("Digest mismatch: "+name)
        if name == "manifest.json":
            continue
        case = json.loads((folder/name).read_text())
        keys = {(r['width'], r['rep']) for r in case['rows']}
        if keys != {(j, k) for j in WIDTHS for k in range(REPEATS)} or len(keys) != len(case['rows']):
            raise ValueError('Incomplete or duplicate queries in '+name)
        record = {}
        for method in METHODS:
            j = case.get(method, method)
            rows = [r for r in case["rows"] if r["width"] == j]
            extra = {"selected":case["bound_seconds"],"pilot_width":case["pilot_seconds"]}.get(method,0)
            record[method] = [j, np.sqrt(np.mean([r["lead_mse"] for r in rows])),
                              np.sqrt(np.mean([r["total_mse"] for r in rows])),
                              np.median([r["seconds"] for r in rows])+extra]
        profiles.append((case,record))
    return profiles


def report(folder, output):
    cases = summarize(folder)
    rng = np.random.default_rng(901)
    indices = np.concatenate([rng.integers(g*PER_GROUP,(g+1)*PER_GROUP,(10000,PER_GROUP))
                              for g in range(3)],axis=1)
    rows = []
    def values(method):
        return np.array([r[method] for _,r in cases])
    for method,label in zip(METHODS,["Fixed 9","Fixed 25","Fixed 65","Certificate","Pilot pairs"]):
        v = values(method)
        choices = "/".join(str(int(sum(v[:,0]==j))) for j in WIDTHS)
        ratios = []
        for k in (2,3):
            ratio = v[:,k]/values(65)[:,k]
            lo,hi = np.quantile(np.median(ratio[indices],axis=1),[.025,.975])
            ratios.append(f"{np.median(ratio):.2f} [{lo:.2f},{hi:.2f}]")
        row = [label,choices,str(int(sum(v[:,1]>TARGET))),f"{np.median(v[:,1])*1e6:.2f}",
               f"{np.median(v[:,2])*1e6:.2f}",f"{np.median(v[:,3])*1000:.1f}",*ratios]
        rows.append(" & ".join(row)+r" \\")
        print(row)
        print("faster than prebuilt 65:", int(sum(v[:,3] < values(65)[:,3])))
        for g in range(3):
            x = v[g*PER_GROUP:(g+1)*PER_GROUP]
            print(g, "over lead/total",sum(x[:,1]>TARGET),sum(x[:,2]>TARGET),"median lead/total",np.median(x[:,1:3],axis=0))
    print("certificate fallbacks",sum(min(c["bounds"].values())>TARGET for c,_ in cases))
    lines = [r"\begin{tabular}{lrrrrrrr}\toprule",r"Rule & Widths & Over & Lead & Total & ms & Total/65 & Time/65 \\ \midrule",
             *rows,r"\bottomrule\end{tabular}"]
    output.write_text("\n".join(lines)+"\n",encoding="utf8",newline="\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=ROOT/"results/width")
    parser.add_argument("--table",type=Path,default=ROOT/"paper/generated/width_table.tex")
    args=parser.parse_args()
    report(args.run,args.table)
