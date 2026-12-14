# How Does Momentum Memory Length Affect Training Speed and Stability?

Team 08 compared AdamW with two target slow-memory lengths in AdEMAMix. In the 1.86M language model, all five matched seeds favored the longer memory at 10,000 updates and the shorter memory at 20,000. The target-crossing time, final loss and trajectory can lead to different conclusions.

## Reproduce the reported numbers first

Run the following command from the repository root. It reads the archived observations and requires no GPU, dataset download or retraining.

```sh
python3 analysis/reproduce.py
```

See [analysis instructions](analysis/README.md) for the outputs and definitions. [Evidence](evidence/) contains measurements from the original runs. Keep it separate from any reruns. Repeated observations of one model at different updates share the same seed and trajectory.

## Recreate the six report figures

The [figure script](report/make_figures.py) reads the same archived observations. With NumPy and Matplotlib installed, run `python3 report/make_figures.py` from the repository root to regenerate the PNG and vector PDF files in [report/figures](report/figures/).

## Optional retraining

Use Python 3.12 on macOS or Linux. From the repository root:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

For the recorded macOS arm64 package versions, substitute `requirements-mac.txt` for `requirements.txt`. With CUDA, install the PyTorch build appropriate for your GPU. File locking uses POSIX `fcntl`. The tests use small CPU examples to check the optimizer recurrence, causal masking, sampling, split identity, model sizes and checkpoint continuation. Test examples never enter the report.

The two neural tasks were measured in FP32 on an Apple M4 with PyTorch 2.15.0 and MPS. Use `--device mps` there, or `--device cpu` or `--device cuda` elsewhere. Sampling and starting weights are paired. MPS kernels can be nondeterministic, so bitwise agreement across retraining runs is not guaranteed. Compare separate hardware runs separately. Training is optional and can take considerable time and disk space.

### 1. Moving Rosenbrock minimum

```sh
python scripts/retrain_toy.py
python scripts/retrain_toy.py --execute
```

The first command checks the [original plan](configs/toy_plan.json) and prints it. The second runs the CPU float64 experiment. Per method, tune on four rates without noise. For seeds 60–64, save the state after update 1,500. Translate the function by (−2, 1) and compare keeping versus zeroing only the slow average. Both branches retain the same future noise stream. This comparison is within each rate and seed. The two AdEMAMix settings selected different rates. The original script also retains its extra AdamW control. See `results/ademamix_toy_01/records.json`, individual `metrics.csv` files and `output/ademamix_toy/analysis.json`. Completed records are reused.

### 2. Fashion-MNIST

```sh
python experiments/14_fashion_adamw_ademamix/run.py --device mps --allow-download
python experiments/14_fashion_adamw_ademamix/analyze.py
```

The first command starts all 30 runs. It downloads the pinned [Fashion-MNIST](https://huggingface.co/datasets/zalando-datasets/fashion_mnist/tree/531be5e2ccc9dba0c201ad3ae567a4f3d16ecdd2) training split if necessary. Exact indices and their hash are in [results/fashion_stage2_confirm](results/fashion_stage2_confirm/). That folder only identifies the 50,000 training and 10,000 validation images. [Configuration](experiments/14_fashion_adamw_ademamix/config.json) fixes two rates, three optimizers and five seeds. The 105,866-parameter CNN trains for 2,000 updates of 128 images and evaluates every 100 updates. The primary rate is 0.001, with 0.0003 as a sensitivity check. Both AdEMAMix runs reach the target mixing weight after 500 updates.

Rerun the same command to resume from saved checkpoints. New summaries appear in `results/fashion_adamw_ademamix_01/summary.csv` and `analysis.json`. If changing devices, use matching new paths with `--out` for training and `--results` for analysis. No official test score enters this comparison.

### 3. Language models

Prepare the training corpus once. This requires network access to the pinned public [RedPajama-v2 sample](https://huggingface.co/datasets/togethercomputer/RedPajama-Data-V2/tree/aa033f6b6480c445557e9118283993403f069f6a). Follow the dataset provider's access terms. No text or pretrained weights are redistributed here.

```sh
python scripts/prepare_language_data.py --allow-download
python scripts/retrain_lm.py small
python scripts/retrain_lm.py large
```

The last two commands only show the plans. For each size, **choose one** of the following routes. The default route fixes the already selected peak rates. Adding `--search` repeats the rate search first, so the selected rates can change on new hardware.

```sh
# Confirmation only, using the reported rates
python scripts/retrain_lm.py small --device mps --execute
python scripts/retrain_lm.py large --device mps --execute

# Alternative: repeat tuning and then confirm the locally selected rates
python scripts/retrain_lm.py small --search --device mps --execute
python scripts/retrain_lm.py large --search --device mps --execute
```

Append `--max-new-steps 1000` to cap an invocation at 1,000 new updates across the study. Repeat exactly the same command to continue. Keep the code, data, versions and device fixed for a given output directory. The training commands never overwrite the archived evidence. Use `--out` for a separate experiment. To avoid duplicate training, keep the same output directory when resuming.

| Protocol | [1.86M](configs/lm_small.json) | [5.29M](configs/lm_large.json) |
|---|---:|---:|
| Width / heads / layers | 128 / 4 / 4 | 256 / 8 / 4 |
| Tuning seeds | 40–42 | 43–45 |
| Confirmation seeds | 50–54 | 40–42 |
| Tuning runs × updates | 36 × 5,000 | 27 × 5,000 |
| Confirmation runs × updates | 15 × 20,000 | 9 × 50,000 |
| Reported peak rates, AdamW / both AdEMAMix | 0.003 / 0.001 | 0.001 / 0.0003 |
| End of mixing warmup and cosine decay in confirmation | 20,000 | 5,000 |
| Full validation milestones, thousands of updates | 5, 10, 20 | 5, 10, 20, 30, 50 |

- **Data.** Normalize whitespace, discard texts shorter than 128 characters, remove exact duplicates and assign documents by the first eight hexadecimal digits of the SHA-256 digest modulo 100. Buckets 0–1 are validation, 2–3 test and 4–99 training. Fit SentencePiece BPE on training text only. The [reference hashes](configs/text_dataset.json) let the runner verify the split, vocabulary and token arrays. The binary tokenizer file can embed a machine-specific training path. The test split is prepared but never scored.
- **Training.** Four sequences of length 128 give 512 prediction targets per update, sampled with replacement from eight million training tokens. Models use tied token/output weights, zero dropout, weight decay 0.1 on matrices and gradient clipping at norm 1. AdamW and AdEMAMix share β₁ = 0.9, β₂ = 0.999 and ε = 10⁻⁸. AdEMAMix ramps α to 8 and the slow β₃ toward 0.999 or 0.9999. The learning rate rises for 200 updates, then follows a cosine curve to 10% of peak. In all tuning runs, mixing warmup and cosine decay end at 5,000 updates. In larger-model confirmation, the runner carries all state through update 5,000 and holds the terminal rate thereafter.
- **Selection.** Choose the lowest mean full-validation cross-entropy among rates with all tuning seeds complete and finite. Break ties toward the lower rate. For the smaller model each method received four candidates, with different endpoints for AdamW and AdEMAMix. For the larger model every method used the same three rates. The original study reused matching AdamW trajectories. This standalone runner trains those controls from scratch when no local run exists.
- **Outputs.** See `runs/<size>_reported/` or `runs/<size>_search/`. Read `selected_rates.json`, `confirmation.json`, and, when requested, `tuning.json`. Each observation points to a directory with a manifest and diagnostic `metrics.csv`. For larger-model runs, the continuation CSV already contains the first 5,000 updates. Do not append the parent CSV again. The fixed diagnostic subset has 8,192 targets every 250 updates. Full validation uses 99,968 targets. Compare target speed using the first of three consecutive diagnostic evaluations at or below 5. Missing crossings remain missing. Training time excludes evaluation and checkpoint saving.

## Implementation and provenance

- The original model, sampling, optimizer setup and training loop are in [src/language_model.py](src/language_model.py) and [scripts/run_language.py](scripts/run_language.py). The original toy and image runners remain intact. The folder also contains shared helpers used in earlier studies. Only the commands above define the experiments for this report.
- [scripts/retrain_lm.py](scripts/retrain_lm.py) is a portable controller for fresh runs. It calls the original training, rate selection, full-validation and state continuation functions. We removed the machine-specific orchestration entry points from the helper modules. The new controller saves full-validation measurements as JSON and keeps the active checkpoint. Its execution order and timing can differ from archived sessions.
- The [AdEMAMix implementation](src/vendor/ademamix/ademamix.py) comes from [Apple's release, commit eb517ed](https://github.com/apple-aiml-research/ml-ademamix/tree/eb517ed3bbc09227e5d062b682723543f6c71f1a). Its [license](src/vendor/ademamix/LICENSE), [acknowledgements](src/vendor/ademamix/ACKNOWLEDGEMENTS) and [file hashes](src/vendor/ademamix/PROVENANCE.json) accompany it. The team used PyTorch AdamW as the baseline.
- [Image run provenance](configs/fashion_provenance.json) records the original source hashes. [The toy plan](configs/toy_plan.json) records the original controller hash. These records refer to the archived measurements, not new results obtained by a reader.
