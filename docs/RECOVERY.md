# Recovering the basket-pricing research

The project asks whether a neural PDE solution can make Monte Carlo pricing more efficient. In the prototype, one network provided a fast price surface, derivatives for hedging, and a control for a simulated payoff. Those are three different numerical outputs. A good fit for one purpose does not guarantee accuracy or efficiency for the others.

## Where the work lives

| Source | What it contains | How it enters the paper |
|---|---|---|
| [option-pricing-DGM at a2ef132](https://github.com/sidg2hp/option-pricing-DGM/tree/a2ef13292e9975f3c1c60c1f35f737260903dbc7) | Gated DGM and MLP, payoff lifting, PDE operator and loss, sampling, training and cluster jobs, scaling, pricing comparisons, Greeks, ablations, two control implementations, figures and drafts | Historical evidence. The appendix identifies dimensions, metric disagreements, path-count caps and ablation limitations. |
| Local neurips_submission at 0a6ced1 | Earlier draft, code snapshot, saved one-dimensional hybrid estimate, comparison tables, sampler and architecture ablations | The saved one-dimensional price can be checked against Black--Scholes. |
| Local compressed project snapshot | 1,140 archive entries. After mapping the nested submission directory to the sibling checkout, all 155 result JSON, JSONL and checkpoint entries inspected had corresponding local paths. 151 matched byte-for-byte. Four differences were three comparison configs and one hybrid summary. No 100-asset checkpoint or per-run results.json was found under the dimension naming conventions d100 or d_100 in the archive. | Recovery cross-check. The manuscript uses the pinned source for historical aggregates. |
| [dgm-mc before this extension](https://github.com/sidg2hp/dgm-mc/tree/f819ed1) | Corrected log-coordinate market and payoff, exact residual training, predictable control, independent pilots, immutable records, audits and a first manuscript | Base for all corrected runs. Its original 18 trained models and diagnostics supply the lower-dimensional comparisons. |
| This branch | Three-seed 25-, 50- and 100-asset DGM fits; tenfold budget ablation at 100 assets; two measured latency workloads | All corresponding results derive from fresh simulations on the local CPU. |

## Interpreting the older results

- The 1D terminal-value control yielded 0.09515635 where the analytic price is 0.10450584. Subtracting a control with an erroneous mean shifts the expected price. Correlation can simultaneously drive the published SE toward zero.
- The high-dimensional scaling and comparison files use different test sets and error metrics. The pinned 100-asset row reports 60.69% direct pricing error. Its reported 5.1-fold hybrid SE reduction has insufficient run-level provenance to serve as a benchmark.
- The historical two-asset ablations compare tanh DGM and MLP, a soft terminal condition, and uniform, risk-neutral and adaptive sampling. The corrected experiments independently ablate control choice, network family, time mesh with oracle gradients, gradient sign and magnitude, and training horizon.
- The corrected DGM-MC path uses a frozen log-price gradient and the next independent Brownian increment. The resulting control has conditional mean zero for any square-integrable frozen gradient. Only its efficacy depends on model quality.
- To trace an individual price, start with the scenario and seed in the relevant records.json, follow its manifest and model metadata, then compare with references.json. The timing comparisons retain their calibration sequences, path counts, price estimates and elapsed times.

The preprint uses one application to answer one statistical question. Cross-payoff generalization, full-state pricing accuracy and superiority over independently tuned neural solvers require additional experiments.
