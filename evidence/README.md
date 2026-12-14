# Archived observations

These UTF-8 JSON Lines files contain measured values from the team runs. They contain no model weights, training documents, or images. Each line is one JSON object. Use `run_key` to join each evaluation to its registry entry. Within a measurement file the pair `(run_key, step)` identifies an observation. Steps count optimizer updates.

| File | Rows | Contents |
|---|---:|---|
| `runs.jsonl` | 217 | One entry per training trajectory or branch, including tuning candidates and earlier controls. `learning_rate_or_peak` gives the fixed rate or original peak. The nested `record` retains original metadata. |
| `toy_evaluations.jsonl` | 6,186 | Objective and coordinates every 25 updates. Shift branches start at 1,500. Read `record.parent` and `record.reset_slow` in the registry to match them. |
| `fashion_evaluations.jsonl` | 630 | Full validation cross-entropy (`loss`) and fraction correct (`accuracy`) every 100 updates. |
| `lm_1.86m_evaluations.jsonl` | 3,285 | Diagnostic language-model measurements every 250 updates. |
| `lm_5.29m_evaluations.jsonl` | 2,376 | Same diagnostics for the larger model. |
| `lm_checkpoints.jsonl` | 207 | Full validation measurements at milestones, one per run and step. Use `full_val_ce` for checkpoint quality. |

In language-model curves, `val_loss` covers 8,192 fixed prediction targets. The full check covers 99,968. `train_seconds` is cumulative training time excluding evaluation and checkpoint writes. The value of `learning_rate` can change with the schedule. `learning_rate_or_peak` in the registry identifies the original setting, even for extended runs. Reused measurements retain `record.reused` where available. Overlapping prefixes of a trajectory appear only once in the evaluation files.

## Which records contribute to the report?

- Toy comparisons pair `mix_1000` and `mix_10000` branches **within** each method, matching seeds 60–64 at the shift. The four-rate deterministic tuning runs and stationary controls remain available.
- Fashion uses `phase=confirm`, seeds 60–64 and both fixed rates. Method order in the report is identified by name. `adamw`, `mix999`, and `mix9999` denote AdamW, AdEMAMix with target 0.999, and AdEMAMix with target 0.9999.
- Language comparisons use `phase=long` and methods `adamw_b09`, `ademamix_b3_0999`, and `ademamix_b3_09999`. Tuning seeds are 40–42 for the smaller model and 43–45 for the larger one. Confirmation seeds are 50–54 and 40–42, respectively. The small-model archive includes additional AdamW settings that are outside the report comparison.
- A checkpoint from the same run, a second rate under the same seed, or a branch from the same starting state does not add another independent seed. The total registry count therefore cannot be used as the sample size.

## Provenance

The files preserve the team's exported numerical logs and original relative paths. Fields such as `source`, `metrics_source` and `parent` identify artifacts in the training workspace. Some of those artifacts, including large checkpoints, are absent here. The [analysis](../analysis/README.md) works entirely from these exports.

`optimizer_version.json` records the upstream AdEMAMix commit and source hashes. `text_dataset.json` gives the corpus revision, source checksums, split rule and tokenization details. `SHA256SUMS` covers all eight JSON/JSONL files with LF line endings. The analysis verifies these checksums before reading observations.
