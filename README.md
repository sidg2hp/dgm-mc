# DGMâ€“MC: cost-aware hybrid neuralâ€“Monte Carlo option pricing

This is an isolated, self-contained reconstruction of the sibling
`dgm_option_pricing/` and `neurips_submission/` research projects. Neither
original folder is modified. It uses Python/PyTorch, but deliberately does not
import legacy modules or reuse their checkpoints or numerical claims.

The intended method is **DGM-MC**: DGM is used both as an amortized batched
pricing/Greek surrogate and as a predictable martingale control inside a fresh
Monte Carlo estimator. An independent pilot can select plain MC, classical
controls, neural controls or a combined control using an explicit cost model.
The neural branch is optional; classical MC is the correctness fallback.

**Status:** research artifact, not an industry standard and not a demonstrated
state-of-the-art method. The legacy terminal-value control variate is biased;
its tiny reported standard error is not evidence of accurate pricing.
See `docs/DGM_MC_POSITIONING.md`, `docs/OPTION_PRICING_DGM_AUDIT.md` and
`docs/AUDIT.md` before using any old results.

The corrected method subtracts a predictable, left-endpoint stochastic integral
from an exactly simulated discounted payoff. A frozen approximate neural model
can change variance, but does not change the estimator's expectation. Coefficients
are fitted on an independent pilot, never on final evaluation paths. Geometric
basket controls and scrambled Sobol provide strong non-neural comparators.
The repository does not claim that DGM-MC is already better than FBSDE or plain
MC at equal total cost; the matched-cost experiment needed for that claim is
specified explicitly.

## Manuscript and measurements

The [frozen two-payoff protocol](configs/matched_protocol.md) compares PDE and direct variance training of the identical gated price-gradient network at five assets. Reproduce the table with `python -m dgm_mc.matched_report --output paper/generated`, replay the twenty checkpoints with `python -m dgm_mc.matched_verify`, and repeat timed training and pricing with `python -m dgm_mc.matched_payoffs --output reruns/matched`. The [raw study](results/matched_payoffs/study.json) records clock times, pilot coefficients and all 600 pricing queries.

The 100-asset benchmark now includes a directly variance-trained symmetric neural control. [Training and scoring](dgm_mc/direct_control.py) and [paired evaluation records](results/direct_control) accompany the DGM results.

[Read the preprint](paper/main.pdf) or [edit the LaTeX source](paper/main.tex). The journal-neutral manuscript includes a gated-network schematic, scaling curves, one-asset Gamma profiles and an appendix separating archived claims from the corrected measurements. Build both upload PDFs and their source archives with `python tools/package_manuscript.py --output ../submission-final/dgm`. Build the reviewer supplement with `python tools/package_reviewer.py --output ../submission-final/dgm/reviewer-supplement.zip`.

At 100 assets, training the same DGM for 400 rather than 40 steps lowered fitted neural RMS sampling error by 40% at the central state. At a fixed 1,024-path evaluation budget, combining the longer-trained gradient with the geometric control lowered RMS SE from 0.000192 to 0.000162. In the timing sensitivity experiment the geometric-only estimator at 16,384 paths achieved smaller RMSE (0.000056 vs 0.000171) and lower median elapsed time (69.2 vs 105.3 ms). Each measurement conditions on the declared software, hardware and market.

| Evidence | Location |
|---|---|
| Original corrected study, 18 models at d=1,5,10 and classical baselines through 100 | [Measurements](results/cpu_verified) |
| Nine new DGM models at d=25,50,100 across three seeds | [Screening run](results/high_dim_screen) |
| Three longer fits at d=100 with paired randomness | [Training ablation](results/d100_budget) |
| Interleaved timing comparison and lower-budget sensitivity | [Calibrated run](results/latency), [sensitivity](results/latency_half) |
| All high-dimensional scenarios, methods and source lineage | [CSV](paper/generated/high_dim_summary.csv), [hashes](paper/generated/high_dim_lineage.json) |
| Price and Greek diagnostics and coverage | [Measurements](results/diagnostics) |
| Historical prototype claims, archived ablations and source audit | [Recovery notes](docs/RECOVERY.md), [original audit](docs/AUDIT.md) |

The extension used a single CPU thread and completed training benchmarks in roughly seven minutes of aggregate elapsed time. Timings for those benchmarks partly overlap. The cost-aware selector is a prototype; the paper evaluates explicit estimator choices.

## Reproduce

Run commands **inside this directory**, not either legacy project:

```bash
python -m pip install -e ".[test]"
python -m pytest -q
python -m dgm_mc.benchmark --config configs/smoke.json --output results/smoke
python -m dgm_mc.benchmark --config configs/cpu_verified.json --output results/reproduction
python -m dgm_mc.report --input results/reproduction
```

Run directories are immutable: a second run at an existing output path fails
rather than silently reusing stale results. Use a new destination for reruns.
Training and evaluation are CPU/float64 by design in this reference version.
The actual run manifest records software, hardware class, source hashes, command,
seeds, and configuration. No paid compute or external service is required.

Regenerate the delivered paper from committed measurements (no training needed):

```bash
python -m dgm_mc.report --input results/cpu_verified --paper-dir paper/generated
python -m dgm_mc.diagnostic_report --input results/diagnostics --output paper/generated
python -m dgm_mc.high_dim_report
python -m dgm_mc.build_paper
python -m dgm_mc.verify
```

The PDF build needs `pdflatex` and `bibtex`. It uses standard packages, disables
shell escape and MiKTeX automatic package installation, and does not change
global settings. Final author/affiliation and conference-format review remain.

To rerun the high-dimensional experiments, set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS to 1 before starting Python. Use unused output directories. The following commands generate fresh measurements, while the manuscript report command above reads the committed measurements. New timings and the calibrated geometric path count can differ by machine.

```bash
python -m dgm_mc.benchmark --config configs/high_dim_screen.json --output results/repeat_screen
python -m dgm_mc.benchmark --config configs/d100_budget.json --output results/repeat_budget
python -m dgm_mc.budget_comparison --run results/repeat_budget --output results/repeat_latency
python -m dgm_mc.budget_comparison --run results/repeat_budget --output results/repeat_half --sensitivity results/repeat_latency/comparison.json
```

Reproduce the independent 1D extension:

```bash
python -m dgm_mc.diagnostics --models results/reproduction/models --output results/reproduction_diagnostics --repeats 80 --paths 1024
```

Try a different spot vector under a checkpoint's recorded market:

```bash
python -m dgm_mc.price --model results/cpu_verified/models/dgm_d5_seed11.json --spots 0.9 0.95 1.0 1.05 1.1 --paths 4096 --steps 16 --seed 901
```

Checkpoint loading uses PyTorch's restricted weights-only mode, validates hashes
and matches market/architecture metadata. It never silently substitutes an
untrained model. The returned interval is an asymptotic research diagnostic.

For this machine, single-thread BLAS settings were used for the measured study:
`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` (set before
Python starts). The manifest records Python 3.10.8, NumPy 2.2.6, SciPy 1.15.3
and PyTorch 2.12.0+cpu. Different numerical libraries/hardware may change timings
and random realizations; scientific replication is not a promise of identical
floating-point bytes. Git preserves the committed evidence's bytes for hash checks.

The optional legacy integrity check requires the two original sibling folders:
`python -m dgm_mc.audit --legacy-parent .. --verify`. It verified 299 eligible
original research files unchanged. No other command requires those folders.

## Layout

- `dgm_mc/`: validated market model, smooth DGM/MLP, exact PDE residual,
  Monte Carlo estimators, cost-aware DGM-MC selection, benchmark and reporting commands.
- `tests/`: mathematical and statistical regression checks.
- `configs/`: small smoke run and declared CPU study.
- `results/`: newly measured records, checkpoints, reference uncertainty,
  generated CSV/figures and summaries. Legacy evidence stays separate.
- `audit/`: hashes and machine-readable checks of inherited artifacts.
- `docs/`: audit, statistical protocol, literature and submission limitations.
- `paper/`: standalone LaTeX manuscript and generated result tables.

No license is assigned to the inherited projects. This reconstruction cites
their provenance and the underlying published methods; licensing and final
authorship should be confirmed by the research owner before broader reuse.
