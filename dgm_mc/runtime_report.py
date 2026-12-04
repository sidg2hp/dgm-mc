"""Summarize the paired portfolio-level accuracy and latency distributions."""
import csv
import json
from pathlib import Path

import numpy as np

from .provenance import ROOT, sha256, write_json
from .high_dim_report import table


def main():
    root = ROOT/"results/runtime_portfolios"
    out = ROOT/"paper/generated"
    receipt = json.loads((root/"completion.json").read_text())
    for name, digest in receipt["files"].items():
        if sha256(root/name) != digest:
            raise ValueError(f"Invalid measurement file {name}")
    refined = ROOT/"results/runtime_reference"
    refined_receipt = json.loads((refined/"completion.json").read_text())
    for name, digest in refined_receipt["files"].items():
        if sha256(refined/name) != digest:
            raise ValueError(f"Invalid reference file {name}")
    counts = json.loads((root/"calibration.json").read_text())["counts"]
    methods = ["poly","split","gh16","gh64"]
    details, rows, timing, ratios, service = [], [], [], [], []
    rng = np.random.default_rng(7753)
    for group in range(3):
        errors = []
        stable_wins = [0,0]
        reference_ratios = []
        possible = {method: [] for method in methods}
        certain = {method: [] for method in methods}
        successes = {method: [] for method in methods}
        for index in range(20):
            sample = json.loads((root/f"{group}_{index}.json").read_text())
            ref = json.loads((refined/f"{group}_{index}.json").read_text())
            if ref["source"] != receipt["files"][f"{group}_{index}.json"]:
                raise ValueError("Refinement uses a different portfolio")
            trials_by_method = {}

            case = []
            for method in methods:
                trials = [r for r in sample["rows"] if r["method"] == method]
                if len(trials) != 12 or not np.isfinite([t["price"] for t in trials]).all():
                    raise ValueError("Invalid repetition block")
                trials_by_method[method] = np.array([r["price"] for r in trials])
                timing.extend(trials)
                # A reference sensitivity band, conditional on a +/-2 SE change
                # in reference price. This is not a simultaneous confidence band.
                deviation = np.abs(trials_by_method[method]-ref["price"])
                early = np.array([r["seconds"] <= .04 for r in trials])
                for target, offset in [(certain, 2*ref["se"]), (possible, -2*ref["se"])]:
                    target[method].append([np.mean(early & (deviation+offset<=tol)) for tol in (1e-5,1e-6)])
                successes[method].append([np.mean([r["seconds"] <= .04 and
                    abs(r["price"]-ref["price"]) <= tol for r in trials]) for tol in (1e-5,1e-6)])
                rmse = np.sqrt(np.mean([(r["price"]-ref["price"])**2 for r in trials]))
                details.append(dict(group=group,portfolio=index,method=method,rmse=rmse,
                                    reference_se=ref["se"],evaluation=counts[method]))
                case.append(rmse)
            ends = [ref["price"] - 2*ref["se"], ref["price"] + 2*ref["se"]]
            wins = [np.mean((trials_by_method["split"]-v)**2) < np.mean((trials_by_method["gh64"]-v)**2) for v in ends]
            stable_wins[0] += int(all(wins))
            stable_wins[1] += int(any(wins))
            reference_ratios.append(ref["se"]/min(case))
            errors.append(case)
        for i, tol in enumerate((1e-5,1e-6)):
            service.append([group,f"{tol:.0e}",*[f"{100*np.mean(np.array(successes[m])[:,i]):.1f} [{100*np.mean(np.array(certain[m])[:,i]):.0f},{100*np.mean(np.array(possible[m])[:,i]):.0f}]" for m in methods]])
        errors = np.array(errors)
        med = np.median(errors,axis=0)
        ratio = errors[:,3]/errors[:,1]
        boot = np.median(ratio[rng.integers(0,20,(10000,20))],axis=1)
        lo,hi = np.quantile(boot,[.025,.975])
        rows.append([group,*[f"{x:.2g}" for x in med],f"{np.median(ratio):.2g}",
                     f"[{lo:.2g}, {hi:.2g}]",int((ratio>1).sum())])
        ratios.append(dict(group=group,median_ratio=float(np.median(ratio)),
                           interval=[float(lo),float(hi)],split_wins=int((ratio>1).sum()), wins_range=stable_wins,
                           median_reference_fraction=float(np.median(reference_ratios))))
    table(out/"runtime_accuracy.tex",["Large","Poly.","Split","GH16","GH64","Ratio","95\\% interval","Wins"],rows)
    table(out/"runtime_service.tex",["Large","Tolerance","Poly.","Split","GH16","GH64"],service)
    costs=[]
    for method in methods:
        trials=[r for r in timing if r["method"]==method]
        active=np.array([r["seconds"] for r in trials])
        response=np.array([r["response"] for r in trials])
        costs.append([method,counts[method]//2,counts[method],f"{1000*np.median(active):.1f}",
                      f"{1000*np.median(response):.1f}",f"{1000*np.quantile(response,.95):.1f}",
                      f"{100*np.mean(active>.04):.1f}"])
    table(out/"runtime_cost.tex",["Method","Pilot","Eval.","Active ms","Slot ms","95th ms","Over (\\%)"],costs)
    with (out/"runtime_summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=details[0]);w.writeheader();w.writerows(details)
    write_json(out/"runtime_lineage.json",dict(completion=sha256(root/"completion.json"),refinement=sha256(refined/"completion.json"),ratios=ratios))


if __name__=="__main__":
    main()

