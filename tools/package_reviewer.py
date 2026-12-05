"""Package the anonymous DGM reproduction materials from a committed Git tree."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


README = """# Reproducing the basket-option control experiments

Extract this entire archive. From its root, in a Python 3.10+ environment,
run the following commands. Installing the dependencies requires access to a
package index or a local wheel cache. All experiments use synthetic inputs.

    python -m pip install -e ".[test]"
    python -m pytest -q
    python reproduce.py

The last command verifies the packaged input hashes, loads the 30 original frozen
checkpoints, replays all 20 matched-objective checkpoints, regenerates the numerical tables and figures in reproduced/,
and compares every corrected LaTeX table with the archived manuscript values.
It also writes the lower-dimensional numerical reports to
results/cpu_verified/reports/. Numerical tables use the archived elapsed times.
PDF metadata and fresh elapsed times can vary between systems.

For a fresh training and evaluation smoke run:

    python -m dgm_mc.benchmark --config configs/smoke.json --output reruns/smoke

For the full studies, set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and
MKL_NUM_THREADS to 1 before starting Python. Install Git for the benchmark's
optional revision capture. Use a fresh destination for each benchmark.

    python -m dgm_mc.matched_payoffs --output reruns/matched
    python -m dgm_mc.matched_report --study reruns/matched/study.json --output reruns/matched-report
    python -m dgm_mc.benchmark --config configs/cpu_verified.json --output reruns/main
    python -m dgm_mc.diagnostics --models reruns/main/models --output reruns/diagnostics --repeats 80 --paths 1024
    python -m dgm_mc.benchmark --config configs/high_dim_screen.json --output reruns/screen
    python -m dgm_mc.benchmark --config configs/d100_budget.json --output reruns/budget
    python -m dgm_mc.direct_control --run reruns/budget --study reruns/direct --transfer-from reruns/budget --table reruns/direct.tex
    python -m dgm_mc.budget_comparison --run reruns/budget --output reruns/latency
    python -m dgm_mc.budget_comparison --run reruns/budget --output reruns/half --sensitivity reruns/latency/comparison.json

The matched-objective experiment also includes its prospective protocol in configs/matched_protocol.md, 20 gradient checkpoints and 600 timed queries. Its report writes per-seed errors and paired contrasts beside the regenerated table.

The runs used Python 3.10.8, NumPy 2.2.6, SciPy 1.15.3 and CPU PyTorch
2.12.0. Experiment manifests specify the seeds, sample sizes, market
dimensions and training budgets. Independent simulations can differ across
library versions. Recalibration on different hardware may select a different
path count. The timing comparisons condition on the saved reference estimate.

The legacy/ directory contains the saved audit summary and the five historical
high-dimensional rows cited in the appendix. Those rows use two different
error definitions. Independent high-dimensional checkpoints and per-run
records supporting their reported SE ratios were unavailable. These historical
numbers are excluded from reproduction comparisons and all corrected estimates.

Repository identifiers have been removed from run manifests and attribution
fields from the historical summary. Package-specific hashes link these review
copies. Simulation records, reference prices, timing observations and model
weights retain their original values. The source inventory refers to the code
at experiment time. Later reporting code can differ. The archive omits Git
history, external prototype trees and manuscript sources.
"""

REPRODUCE = '''"""Verify the inputs, regenerate reports and compare manuscript tables."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from dgm_mc.checkpoint import load_model

root = Path(__file__).resolve().parent
os.chdir(root)
for name, digest in json.loads(Path("checksums.json").read_text()).items():
    if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch: {name}")
models = sorted(Path("results").glob("*/models/*.json"))
for metadata in models:
    load_model(metadata)
out = Path("reproduced")
out.mkdir(exist_ok=True)
for module, args in [
    ("matched_verify", []),
    ("matched_report", ["--output", str(out)]),
    ("report", ["--input", "results/cpu_verified", "--paper-dir", str(out)]),
    ("diagnostic_report", ["--input", "results/diagnostics", "--output", str(out)]),
    ("high_dim_report", ["--output", str(out)]),
    ("direct_control", ["--study", "results/direct_control", "--table", str(out / "direct_control.tex")]),
]:
    subprocess.run([sys.executable, "-m", "dgm_mc." + module, *args], check=True)
tables = sorted(Path("expected").glob("*.tex"))
for table in tables:
    if table.read_text() != (out / table.name).read_text():
        raise ValueError(f"Regenerated table differs: {table.name}")
print(f"Loaded {len(models)} checkpoints and reproduced {len(tables)} manuscript tables.")
'''


def encoded(obj):
    return (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()


def package(repo, revision, output):
    archive = subprocess.check_output(["git", "-C", str(repo), "archive", "--format=zip",
                                       revision, "configs", "tests", "dgm_mc", "pyproject.toml",
                                       "results", "audit/legacy_checks.json",
                                       "audit/legacy_high_dim_reported.json", "paper/generated"])
    files = {}
    with ZipFile(BytesIO(archive)) as source:
        for entry in source.infolist():
            name = entry.filename
            if entry.is_dir() or "/reports/" in name or name in {
                "dgm_mc/verify.py", "dgm_mc/audit.py", "dgm_mc/build_paper.py"
            }:
                continue
            if name.startswith("paper/generated/"):
                if not name.endswith(".tex") or name.endswith("legacy_high_dim_table.tex"):
                    continue
                name = "expected/" + Path(name).name
            if name.startswith("audit/"):
                name = "legacy/" + Path(name).name
            files[name] = source.read(entry)

    # Verify existing links before replacing only the anonymity-sensitive ones.
    for name in sorted(files):
        if not name.endswith("/manifest.json"):
            continue
        manifest = json.loads(files[name])
        del manifest["git_revision"]
        completion_name = name.replace("manifest.json", "completion.json")
        completion = json.loads(files[completion_name])
        for artifact, digest in completion["artifact_sha256"].items():
            path = name.rsplit("/", 1)[0] + "/" + artifact
            if sha256(files[path]).hexdigest() != digest:
                raise ValueError(f"Source artifact mismatch: {path}")
        files[name] = encoded(manifest)
        completion["artifact_sha256"]["manifest.json"] = sha256(files[name]).hexdigest()
        if completion_name == "results/d100_budget/completion.json":
            old_budget_digest = sha256(files[completion_name]).hexdigest()
        files[completion_name] = encoded(completion)
    for study in ["latency", "latency_half"]:
        name = f"results/{study}/comparison.json"
        record = json.loads(files[name])
        if record["source_completion"] != old_budget_digest:
            raise ValueError(f"Source run mismatch: {name}")
        record["source_completion"] = sha256(files["results/d100_budget/completion.json"]).hexdigest()
        files[name] = encoded(record)
    historical = "legacy/legacy_high_dim_reported.json"
    legacy = json.loads(files[historical])
    files[historical] = encoded({"label": "unverified_historical_aggregates", "rows": legacy["rows"],
                                 "status": legacy["status"]})
    files["README.md"] = README.encode()
    files["reproduce.py"] = REPRODUCE.encode()
    files["checksums.json"] = encoded({k: sha256(v).hexdigest() for k, v in sorted(files.items())})
    output.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(output, "w") as package_zip:
        for name, content in sorted(files.items()):
            entry = ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            package_zip.writestr(entry, content, compress_type=ZIP_DEFLATED, compresslevel=9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    package(args.repo, args.revision, args.output)
