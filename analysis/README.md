# Recompute the reported measurements

From the repository root, run

```sh
python3 analysis/reproduce.py
```

Python 3.9 or later is sufficient. The calculation is offline, uses the standard library, and does not train a model. It prints the main results and writes 12 CSV files in `analysis/results/`. To preserve the included copies, choose a different directory with `--output PATH`. Floating-point rounding in the last few digits can depend on the Python version.

The script checks the [archived evidence](../evidence/README.md), joins records by run, reconstructs the selected learning rates, checks seed matching, and recomputes each statistic from recorded evaluations. It also compares the reconstructed target, spike and late-fluctuation measurements against saved run metadata wherever applicable. The checksums intentionally bind this script to the archived report evidence. See the repository README for fresh training.

## Where to look

| Question | Files in `results/` |
|---|---|
| What happened on each task and seed? | `main_results.csv`, `by_seed.csv` |
| How did the ranking change with training? | `quality_by_seed.csv`, `paired_ce.csv` |
| Did keeping the slow average help after the shift? | `toy.csv`, `toy_by_seed.csv` |
| Which learning rates were selected? | `tuning.csv` |
| How did the methods compare at the same recorded training time? | `timing.csv`, `timing_by_seed.csv` |

**Speed.** The target step is the first of three consecutive evaluations at or below the cutoff. Fashion uses full-validation cross-entropy (CE) ≤ 0.5 and language models use diagnostic CE ≤ 5. Blank target steps indicate that a run never satisfied the rule within budget. Always read the number reaching the target alongside the conditional mean. If no run reaches it, the mean is blank.

**Quality and uncertainty.** For the image model, final CE and accuracy use the 10,000 validation images. For language models, checkpoint quality uses the full validation measurements. Lower CE is better. Each paired difference subtracts the reference from the named method at the same seed and step. The exploratory 95% interval is the sample mean plus or minus the corresponding Student t critical value times the sample SD of paired differences divided by the square root of the pair count. Only two or four degrees of freedom are available. Intervals describe variability over seeds in the tested setting, without a multiple-comparison correction.

**Stability.** An increase counts if the next measured CE exceeds 1.2 times the previous value. For language models, the late statistic fits a straight line to log diagnostic CE against update number over the last 1,000 updates, including both endpoints. It takes the sample SD of the five residuals in each run, then averages across seeds. A peak measurement can come from anywhere in the run.

**Toy experiment.** Within a matched pair, only the slow average is cleared. Differences use reset minus keep. The endpoint is the objective at step 3,000. The trajectory score averages `log(1 + objective)` over 61 observations from the instant of the shift through the end. Each method's fixed rate was selected by its final objective on a separate clean trajectory. Rates differ across the two memory settings.

**Timing.** For each larger-model run, take the last diagnostic reading at or before 5, 10 and 15 training minutes. Average across seeds after selecting the per-run readings. These separate sessions support a descriptive comparison.

## Additional checks on the same runs

The following analyses are exploratory. They reuse the original trajectories and add no independent observations.

- `target_sensitivity.csv` repeats the three-evaluation rule at alternative cutoffs. For example, at CE 5.3 all three larger-model long-memory runs qualify, while at CE 5 none do.
- `spike_sensitivity.csv` counts increases above 10%, 20% and 30% by seed on the larger model. One long-memory run exceeds all three cutoffs. A second exceeds the two lower cutoffs.
- `leave_one_out.csv` omits each larger-model seed in turn and recomputes the final mean CE difference between the two AdEMAMix settings. The difference stays positive in all three cases. The primary analysis retains every seed.
