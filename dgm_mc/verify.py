"""Verify committed results, report lineage, checkpoint metadata, and paper."""
import json
from pathlib import Path

from .checkpoint import load_model
from .provenance import ROOT, sha256
from .report import load_verified


def verify_hashes(folder, mapping):
    for name, digest in mapping.items():
        if sha256(folder / name) != digest:
            raise ValueError(f"Integrity failure: {folder.name}/{name}")


def main():
    run = ROOT / "results/cpu_verified"
    data = load_verified(run)
    config = data["manifest"]["config"]
    scenarios = len(config["moneyness"])
    classical = len(set(config["dimensions"] + config["classical_dimensions"])) * scenarios * config["repeats"] * 4
    neural = len(config["dimensions"]) * len(config["architectures"]) * len(config["training_seeds"]) * scenarios * config["repeats"] * 3
    if len(data["records"]) != classical + neural:
        raise ValueError("Estimate count does not match declared protocol")
    for meta in sorted((run / "models").glob("*.json")):
        load_model(meta)
    reports = run / "reports"
    lineage = json.loads((reports / "lineage.json").read_text())
    verify_hashes(reports, lineage["outputs"])
    if sha256(run / "completion.json") != lineage["input_completion_sha256"]:
        raise ValueError("Report lineage does not match run")
    diagnostics = ROOT / "results/diagnostics"
    completion = json.loads((diagnostics / "completion.json").read_text())
    if completion["status"] != "complete":
        raise ValueError("Incomplete diagnostics")
    verify_hashes(diagnostics, completion["artifact_sha256"])
    verify_hashes(run / "models", completion["source_models"])
    paper = ROOT / "paper"
    receipt = json.loads((paper / "build_receipt.json").read_text())
    verify_hashes(paper, {"main.tex": receipt["source_sha256"], "references.bib": receipt["bibliography_sha256"],
                          "main.pdf": receipt["pdf_sha256"]})
    verify_hashes(paper / "generated", receipt["generated_sha256"])
    verify_hashes(paper, receipt["support_sha256"])
    extensions = json.loads((paper / "generated/high_dim_lineage.json").read_text())
    for name in ("high_dim_screen", "d100_budget"):
        folder = ROOT / "results" / name
        verify_hashes(folder, {"completion.json": extensions[name]})
        data_ext = load_verified(folder)
        for metadata in (folder / "models").glob("*.json"):
            load_model(metadata)
        if len(data_ext["records"]) != data_ext["completion"]["records"]:
            raise ValueError("High-dimensional estimate count mismatch")
    for name in ("latency", "latency_half"):
        folder = ROOT / "results" / name
        verify_hashes(folder, {"comparison.json": extensions[name]})
        comparison = json.loads((folder / "comparison.json").read_text())
        if (comparison["source_completion"] != extensions["d100_budget"] or
                len(comparison["records"]) != 144):
            raise ValueError("Latency study provenance mismatch")
    lineage = json.loads((paper / "generated/conditional_lineage.json").read_text())
    for name in ("reveal", "split", "certificate", "portfolios", "quadrature"):
        folder = ROOT / "results" / name
        verify_hashes(folder, {"completion.json": lineage[name]})
        files = json.loads((folder / "completion.json").read_text())["files"]
        verify_hashes(folder, files)
        if name == "certificate":
            for filename in files:
                if filename != "manifest.json":
                    source_hash = json.loads((folder / filename).read_text())["source_sha256"]
                    verify_hashes(ROOT / "results/split", {filename: source_hash})
    runtime = ROOT / "results/runtime_portfolios"
    runtime_lineage = json.loads((paper / "generated/runtime_lineage.json").read_text())
    verify_hashes(runtime, {"completion.json": runtime_lineage["completion"]})
    verify_hashes(runtime, json.loads((runtime / "completion.json").read_text())["files"])
    refined = ROOT / "results/runtime_reference"
    verify_hashes(refined, {"completion.json": runtime_lineage["refinement"]})
    verify_hashes(refined, json.loads((refined / "completion.json").read_text())["files"])
    for study in ("width", "width_reference", "equal_paths"):
        folder = ROOT / "results" / study
        verify_hashes(folder, json.loads((folder / "completion.json").read_text())["files"])
    from .width_reference import score
    score(ROOT / "results/width", ROOT / "results/width_reference")
    print("Verified the conditional-control records, their manuscript, and the earlier DGM evidence.")


if __name__ == "__main__":
    main()
