# Matched training and pricing budgets

The protocol fixed 8 seconds per fit and 250 milliseconds per pricing query. Each range below spans the five model initializations. Training setup includes the discarded update and fresh optimizer initialization.

| Payoff | Objective | Fit time (s) | Updates | Training warm-up + initialization (s) | Pricing warm-up (ms) |
|---|---|---:|---:|---:|---:|
| arithmetic | pde | 8.008–8.030 | 404–477 | 0.019–4.291 | 7.31–34.07 |
| arithmetic | variance | 8.001–8.004 | 1393–1538 | 0.009–0.038 | 6.65–13.66 |
| max | pde | 8.001–8.008 | 393–529 | 0.016–0.033 | 7.79–18.92 |
| max | variance | 8.002–8.003 | 1287–1626 | 0.009–0.022 | 7.22–11.16 |

All 600 timed queries took 250.00–268.57 ms. The online deadline includes block simulation and aggregation. The reported pilot and training costs apply once per reusable model and coefficient fit. The archived query times exclude those costs.

## Paired contrasts

Each ratio divides the directly trained model's error by its comparator's error. The RMSE interval uses 10,000 paired bootstrap draws resampling five seed groups and twelve query indices within group. It conditions on the reference value. Per-seed fixed SE ratios appear in seed order 11, 29, 47, 71, 97.

| Payoff | Comparator | RMS fixed SE ratio | Per-seed fixed SE ratios | Timed RMSE ratio | 95% bootstrap interval |
|---|---|---:|---|---:|---|
| arithmetic | pde | 1.020 | 1.027, 1.047, 1.005, 1.033, 0.991 | 0.982 | 0.837–1.209 |
| arithmetic | geometric | 0.921 | 0.919, 0.916, 0.924, 0.930, 0.914 | 10.955 | 7.284–16.116 |
| arithmetic | geo_vanilla | 1.336 | 1.353, 1.332, 1.326, 1.341, 1.326 | 13.680 | 9.364–19.519 |
| max | pde | 0.860 | 0.855, 0.869, 0.922, 0.836, 0.812 | 0.968 | 0.799–1.204 |
| max | geometric | 0.485 | 0.451, 0.477, 0.542, 0.478, 0.476 | 5.076 | 3.387–7.574 |
| max | geo_vanilla | 0.803 | 0.744, 0.784, 0.906, 0.797, 0.779 | 7.218 | 4.761–10.380 |

## Independent reference checks

- arithmetic: 0.079682833, scramble SE 0.000000587.
- max: 0.258622824, scramble SE 0.000005103.

Post hoc one-dimensional best-of quadrature gives 0.258617504. All timed ratios use the prespecified Sobol reference.
