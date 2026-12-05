# Conditional Monte Carlo for Concentrated Lognormal Baskets

[Read the paper](paper/main.pdf) Â· [Edit the manuscript](paper/main.tex) Â· [Download the results by experiment, case, and method](paper/generated/conditional_summary.csv)

This branch develops a conditional control variate for weighted European basket calls. A fixed, positive ReLU network approximates the payoff after integration of a common market shock. Its hinges have exact conditional prices given the sum of the smaller exposures. Five independently fitted moment coefficients handle that remaining sum. The paper proves an all-input variance bound for the leading-asset contribution and a separate oracle bound for a diversified remainder.

The original DGMâ€“MC investigation remains available as a [separate paper and computational artifact](https://github.com/sidg2hp/dgm-mc/tree/codex/dgm-final). [Recovery notes](docs/RECOVERY.md) document the original projects and historical claims.

## Experiments

| Evidence | Location |
|---|---|
| Prospective certificate-guided width choice against fixed widths and a paired pilot rule | [Frozen protocol](docs/WIDTH_PROTOCOL.md), [48 portfolios](results/width) |
| Fixed 40 ms slot including fitting across 60 independently sampled portfolios | [Runtime experiment](results/runtime_portfolios), [case-level results](paper/generated/runtime_summary.csv) |
| Equal-path comparison against optimized 64-node quadrature on 20 single-heavy baskets | [960 timed queries](results/equal_paths), [paired analysis](dgm_mc/equal_paths_report.py) |
| Sequential reveal architecture, ordering and parameter-sharing ablations | [Reveal study](results/reveal) |
| Split architecture, unconstrained readout, individual heads and secant interpolation | [Split study](results/split) |
| Strike-quantization width sweep, independent selection, classical controls, and factorial study | [Certificate study](results/certificate) |
| Portfolios at 64 and 256 assets with zero, one and two large positions | [Portfolio study](results/portfolios) |
| Gaussâ€“Hermite evaluation, high-accuracy conditional checks and uncorrected lower spline | [Quadrature study](results/quadrature) |

The prospective width rule and portfolio generator were frozen before the held-out run in commit `3550a62`. The certificate chose 25 cells on 14 portfolios and 65 on 34. All 48 choices qualified for the leading-component SE target, while the median paired time ratio to fixed 65 was 1.06 including selection.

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
python -m dgm_mc.width_study --output results/repeat_width
python -m dgm_mc.width_reference --generate --source results/repeat_width --output results/repeat_width_reference
python -m dgm_mc.reveal_study --output results/repeat_reveal
python -m dgm_mc.split_study --output results/repeat_split
python -m dgm_mc.certificate_study --split-run results/repeat_split --output results/repeat_certificate
python -m dgm_mc.portfolio_study --output results/repeat_portfolios
python -m dgm_mc.quadrature_study --output results/repeat_quadrature
python -m dgm_mc.runtime_study --output results/repeat_runtime
python -m dgm_mc.runtime_reference --run results/repeat_runtime --output results/repeat_reference
```

To regenerate the paper from the committed runs:

```sh
python -m dgm_mc.width_report
python -m dgm_mc.width_reference
python -m dgm_mc.conditional_report
python -m dgm_mc.runtime_report
python -m dgm_mc.build_paper
python -m dgm_mc.verify
python -m pytest -q
```

The report verifies the experiment receipts before reading any rows. The PDF requires pdflatex and bibtex. The full manifest, seeds, per-repetition estimates, sampled reference uncertainty and timed workloads accompany each run. The public manuscript and anonymous review copy use a journal-neutral layout. The project owner confirmed sole ownership. To build a blinded reviewer PDF, editable TeX, and an anonymous supplement, run python -m dgm_mc.review_package --output ../submission with PyMuPDF installed.
