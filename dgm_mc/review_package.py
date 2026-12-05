"""Build a journal-neutral anonymous PDF, TeX source and reproducibility archive."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

import fitz

from .provenance import ROOT


def review_text(source):
    title = re.search(r"\\title\{([^}]+)\}", source).group(1)
    source = re.sub(r"\\author\{[^\n]*", lambda _: r"\author{Anonymous manuscript}\date{}", source)
    metadata = r"\hypersetup{pdfauthor={},pdftitle={" + title + "}}"
    source = source.replace(r"\begin{document}", metadata + "\n" + r"\begin{document}")
    start=source.index("All inputs, experiment manifests")
    end=source.index("All runs used float64",start)
    source=source[:start]+r"""The anonymous supplement provides code and numerical records for all conditional-control studies. The historical DGM comparator used predictable spatial gradients over eight time steps. At 100 assets its central combined RMS SE was $1.62\times10^{-4}$ at 1,024 evaluation paths and 400 training updates. The split estimator is fitted independently and uses fresh paths.

"""+source[end:]
    return source.replace(r"\clearpage\input{checklist.tex}","")


def build_manuscript(dest):
    paper=ROOT/"paper"
    with TemporaryDirectory() as tmp:
        stage=Path(tmp)
        tex=review_text((paper/"main.tex").read_text(encoding="utf8"))
        (stage/"main.tex").write_text(tex,encoding="utf8")
        shutil.copyfile(paper/"references.bib",stage/"references.bib")
        for name in sorted(set(re.findall(r"\{(generated/[^}]+)\}",tex))):
            target=stage/name
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(paper/name,target)
        with ZipFile(dest/"manuscript-source.zip","w",ZIP_DEFLATED) as z:
            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    z.write(path,path.relative_to(stage))
        env=os.environ.copy()
        env["PATH"]=os.pathsep.join(p for p in env["PATH"].split(os.pathsep) if p and Path(p.strip('"')).is_dir())
        latex=["pdflatex","-halt-on-error","-interaction=nonstopmode","-no-shell-escape","main.tex"]
        for cmd in [latex,["bibtex","main"],latex,latex]:
            task=subprocess.run(cmd,cwd=stage,env=env,capture_output=True,timeout=120)
            if task.returncode:
                raise RuntimeError(task.stdout[-4000:])
        log=(stage/"main.log").read_text(errors="replace")
        if "Overfull" in log or "undefined" in log.lower():
            raise RuntimeError("Resolve manuscript build warnings")
        with fitz.open(stage/"main.pdf") as doc:
            meta=doc.metadata
            for key in ["creationDate","modDate","author"]:
                meta[key]=""
            doc.set_metadata(meta)
            payload=doc.tobytes(garbage=4,deflate=True)
        with fitz.open(stream=payload,filetype="pdf") as check:
            content=" ".join(page.get_text()+str(page.get_links()) for page in check)
            full=(content+str(check.metadata)+str(check.get_toc())+str(check.get_xml_metadata())).lower()
            for phrase in ("siddhartha","sidg2hp","github.com","03638f8","independent research preprint"):
                if phrase in full:
                    raise ValueError(f"Identity in reviewer manuscript: {phrase}")
        (dest/"basket-options-anonymous.pdf").write_bytes(payload)


def supplement(dest):
    studies=["reveal","split","certificate","portfolios","quadrature","runtime_portfolios","runtime_reference","equal_paths","width","width_reference"]
    modules=["__init__","certified","conditional_split","conditional_report","portfolio_study",
             "provenance","reveal","reveal_study","split_study","certificate_study","quadrature_study",
             "runtime_study","runtime_reference","runtime_report","high_dim_report","report","equal_paths","equal_paths_report","width_study","width_report","width_reference","width_figure"]
    with ZipFile(dest/"reviewer-supplement.zip","w",ZIP_DEFLATED) as z:
        def add(name,data):
            content=data.lower()
            if any(word in content for word in (b"sidg2hp",b"siddhartha",b"c:\\users",b"github.com/sid")):
                raise ValueError("Identity in "+name)
            z.writestr(name,data)
        for name in modules:
            path="dgm_mc/"+name+".py"
            add(path,(ROOT/path).read_bytes())
        for name in ["configs/reveal.json","configs/split.json","tests/test_conditional_split.py","docs/WIDTH_PROTOCOL.md"]:
            add(name,(ROOT/name).read_bytes())
        for study in studies:
            folder=ROOT/"results"/study
            completion=json.loads((folder/"completion.json").read_text())
            for name,digest in completion["files"].items():
                data=(folder/name).read_bytes()
                if hashlib.sha256(data).hexdigest()!=digest:
                    raise ValueError("Source digest mismatch")
                if name=="manifest.json":
                    manifest=json.loads(data)
                    manifest.pop("git_revision",None)
                    data=json.dumps(manifest,indent=2).encode()
                    completion["files"][name]=hashlib.sha256(data).hexdigest()
                add("results/"+study+"/"+name,data)
            add("results/"+study+"/completion.json",json.dumps(completion,indent=2).encode())
        z.writestr("paper/generated/","")
        add("README.txt",b"""Reviewer reproduction materials

Use Python 3.10 with numpy, scipy, matplotlib, torch, threadpoolctl, and pytest. Software versions
for the measurements are recorded in each study manifest. Set OPENBLAS_NUM_THREADS,
MKL_NUM_THREADS, and OMP_NUM_THREADS to 1 before starting Python.
From the extracted directory run:
python -m pytest -q tests/test_conditional_split.py
python -m dgm_mc.conditional_report
python -m dgm_mc.runtime_report
python -m dgm_mc.equal_paths_report
python -m dgm_mc.width_report
python -m dgm_mc.width_reference
python -m dgm_mc.width_figure

These reports validate input checksums and generate the manuscript tables.
To repeat the new fixed-time study run:
python -m dgm_mc.runtime_study --output results/runtime_repeat
python -m dgm_mc.runtime_reference --run results/runtime_repeat --output results/reference_repeat

Repeat the matched-path optimized GH64 sensitivity against the archived references:
python -m dgm_mc.equal_paths --output results/equal_paths_repeat
python -m dgm_mc.equal_paths_report --run results/equal_paths_repeat

Repeat the prospective width experiment using the frozen protocol in docs/WIDTH_PROTOCOL.md:
python -m dgm_mc.width_study --output results/width_repeat
python -m dgm_mc.width_report --run results/width_repeat --table width_repeat.tex
python -m dgm_mc.width_reference --generate --source results/width_repeat --output results/width_reference_repeat

Other fresh-run entry points are reveal_study, split_study, portfolio_study and
quadrature_study (each accepts --output). certificate_study also needs --split-run
pointing at the split_study output. Timing and frozen path counts vary by machine.
The archive omits personal repository pointers and records hashes of the redacted
manifests. The price and timing records retain their original bytes.
""")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    build_manuscript(args.output)
    supplement(args.output)


if __name__=="__main__":
    main()

