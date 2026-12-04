"""Build self-contained named and anonymous manuscript uploads."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


def build(paper, output, anonymous):
    source = (paper / "main.tex").read_text(encoding="utf8")
    author_modes = re.compile(r"\\ifdefined\\reviewcopy\s*(.*?)\s*\\else\s*(.*?)\s*\\fi", re.S)
    source, count = author_modes.subn(lambda m: m.group(1 if anonymous else 2), source)
    if count != 1:
        raise ValueError("Expected a single reviewer author switch")
    files = sorted(set(re.findall(r"\\(?:input|includegraphics)(?:\[[^\]]*\])?\{(generated/[^}]+)\}", source)))
    tag = "journal" if anonymous else "preprint"
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join(p for p in env["PATH"].split(os.pathsep) if p and Path(p.strip('"')).is_dir())
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "generated").mkdir()
        (folder / "main.tex").write_text(source, encoding="utf8")
        files += ["references.bib", "plot_gamma.py", "plot_architecture.py"]
        for name in files:
            shutil.copyfile(paper / name, folder / name)
        latex = ["pdflatex", "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
        for cmd in [latex, ["bibtex", "main"], latex, latex]:
            proc = subprocess.run(cmd, cwd=folder, env=env, capture_output=True, timeout=120)
            if proc.returncode:
                raise RuntimeError(proc.stdout[-3000:])
        log = (folder / "main.log").read_text(errors="replace")
        if "undefined" in log.lower() or "Overfull" in log:
            raise ValueError("Resolve outstanding TeX warnings")
        shutil.copyfile(folder / "main.pdf", output / f"dgm-{tag}.pdf")
        with ZipFile(output / f"dgm-{tag}-source.zip", "w", ZIP_DEFLATED) as archive:
            for name in ["main.tex", "main.bbl", *files]:
                archive.write(folder / name, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    output = parser.parse_args().output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for anonymous in [False, True]:
        build(Path(__file__).resolve().parents[1] / "paper", output, anonymous)
