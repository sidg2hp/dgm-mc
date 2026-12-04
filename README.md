# When One Asset Carries the Basket

[Read the paper](paper/main.pdf) · [Edit the manuscript](paper/main.tex) · [Download the results by experiment, case, and method](paper/generated/conditional_summary.csv)

This branch develops a conditional control variate for weighted European basket calls. A fixed, positive ReLU network approximates the payoff after integration of a common market shock. Its hinges have exact conditional prices given the sum of the smaller exposures. Five independently fitted moment coefficients handle that remaining sum. The paper proves an all-input variance bound for the leading-asset contribution and a separate oracle bound for a diversified remainder.

The original DGM–MC investigation remains available as a [separate paper and computational artifact](https://github.com/sidg2hp/dgm-mc/tree/03638f8). [Recovery notes](docs/RECOVERY.md) document the original projects and historical claims.

## Experiments

| Evidence | Location |
|---|---|
| Sequential reveal architecture, ordering and parameter-sharing ablations | [Reveal study](results/reveal) |
| Split architecture, unconstrained readout, individual heads and secant interpolation | [Split study](results/split) |
| Strike-quantization width sweep, independent selection, classical controls, and factorial study | [Certificate study](results/certificate) |
| Portfolios at 64 and 256 assets with zero, one and two large positions | [Portfolio study](results/portfolios) |
| Gauss–Hermite evaluation, high-accuracy conditional checks and uncorrected lower spline | [Quadrature study](results/quadrature) |

The concentrated 100-asset case favors the split, while the diffuse 100-asset case favors the global polynomial. The proof certifies one component of the sampling variance. The portfolio experiments and the deterministic quadrature comparison include regimes in which other methods attain smaller error.

## Reproduction

Run from the repository root. The study used Python 3.10, NumPy, SciPy, Matplotlib and CPU PyTorch. Install with `python -m pip install -e ".[test]"`. On PowerShell set the numerical library thread counts before running Python:

```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
```

The following commands rerun the experiments in new, immutable directories. The certificate study consumes the verified split run.

```sh
python -m dgm_mc.reveal_study --output results/repeat_reveal
python -m dgm_mc.split_study --output results/repeat_split
python -m dgm_mc.certificate_study --split-run results/repeat_split --output results/repeat_certificate
python -m dgm_mc.portfolio_study --output results/repeat_portfolios
python -m dgm_mc.quadrature_study --output results/repeat_quadrature
```

To regenerate the paper from the committed runs:

```sh
python -m dgm_mc.conditional_report
python -m dgm_mc.build_paper
python -m dgm_mc.verify
python -m pytest -q
```

The report verifies the experiment receipts before reading any rows. The PDF requires pdflatex and bibtex. The full manifest, seeds, per-repetition estimates, sampled reference uncertainty and timed workloads accompany each run. The public manuscript uses the official NeurIPS 2026 preprint style. Authorship and the licensing of inherited assets require owner review before submission.
