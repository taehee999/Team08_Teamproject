"""Recompute Team 08's numerical results from recorded evaluations, without training."""

import argparse
import csv
import json
import math
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evidence"
A, S, L = "AdamW", "AdEMAMix .999", "AdEMAMix .9999"
NAMES = {
    "adamw": A,
    "mix999": S,
    "mix9999": L,
    "adamw_b09": A,
    "ademamix_b3_0999": S,
    "ademamix_b3_09999": L,
    "mix_1000": S,
    "mix_10000": L,
    "adamw_short": A,
}
SMALL, LARGE = "lm_1.86m", "lm_5.29m"
SEEDS = {
    "toy": range(60, 65),
    "fashion": range(60, 65),
    SMALL: range(50, 55),
    LARGE: range(40, 43),
}
# Quantiles of the standard Student t distribution, P(T <= t) = .975.
T975 = {2: 4.302652729696142, 4: 2.7764451051977987}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def rows(name):
    with (DATA / (name + ".jsonl")).open(encoding="utf8") as f:
        return [json.loads(line) for line in f]


def group(records, *columns):
    result = defaultdict(list)
    for r in records:
        result[tuple(r[c] for c in columns)].append(r)
    return result


def first_hit(points, column, cutoff):
    """Return the first of three qualifying observations, or None if censored."""
    consecutive = 0
    for i, p in enumerate(points):
        consecutive = consecutive + 1 if p[column] <= cutoff else 0
        if consecutive == 3:
            return points[i - 2]["step"]
    return None


def residual_sd(points):
    """Sample SD of residuals around a line fit to the last 1,000 updates of log CE."""
    tail = [p for p in points if p["step"] >= points[-1]["step"] - 1000]
    check(len(tail) == 5, "Unexpected LM evaluation cadence")
    xs = [p["step"] - tail[2]["step"] for p in tail]
    ys = [math.log(p["val_loss"]) for p in tail]
    slope = sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)
    return stdev(y - slope * x for x, y in zip(xs, ys))


def reached(values):
    observed = [v for v in values if v is not None]
    return {
        "n": len(values),
        "reached": len(observed),
        "mean_updates_if_reached": mean(observed) if observed else None,
    }


def contrast(values):
    n = len(values)
    center = mean(values)
    width = T975[n - 1] * stdev(values) / math.sqrt(n)
    return {
        "n": n,
        "mean_difference": center,
        "ci95_low": center - width,
        "ci95_high": center + width,
        "negative": sum(v < 0 for v in values),
        "tied": sum(v == 0 for v in values),
        "positive": sum(v > 0 for v in values),
    }


def read_evidence():
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        expected, filename = line.split(None, 1)
        content = (DATA / filename).read_bytes().replace(b"\r\n", b"\n")
        check(sha256(content).hexdigest() == expected, f"Evidence changed: {filename}")
    runs = {r["run_key"]: r for r in rows("runs")}
    check(len(runs) == 217, "Incomplete run registry")
    series, checkpoints = defaultdict(list), defaultdict(dict)
    for study in SEEDS:
        for p in rows(study + "_evaluations"):
            k = p["run_key"]
            check(
                all(runs[k][c] == p[c] for c in ("study", "phase", "method", "seed")),
                f"Inconsistent metadata for {k}",
            )
            series[k].append(p)
    for p in rows("lm_checkpoints"):
        k, step = p["run_key"], p["step"]
        check(
            k in runs
            and step not in checkpoints[k]
            and p["evaluated_targets"] == 99968,
            f"Invalid full validation record for {k} at {step}",
        )
        checkpoints[k][step] = p
    for k, r in runs.items():
        seq = series[k]
        seq.sort(key=lambda p: p["step"])
        start = 1500 if r["phase"] == "shift" else 0
        stride = {"toy": 25, "fashion": 100}.get(r["study"], 250)
        check(
            [p["step"] for p in seq]
            == list(range(start, r["endpoint_step"] + 1, stride)),
            f"Incomplete, duplicated or irregular evaluations for {k}",
        )
        if r["study"] in (SMALL, LARGE):
            check(all(p["val_tokens"] == 8192 for p in seq), "Diagnostic size changed")
            check(
                r["endpoint_step"] in checkpoints[k], f"Missing full validation for {k}"
            )
    return runs, series, checkpoints


def learning_rates(runs, series, checkpoints, out):
    # Reselect the rate on the tuning runs only. Keep original candidate grids.
    candidates = defaultdict(list)
    for k, r in runs.items():
        if r["phase"] != "tune" or r["method"] not in NAMES:
            continue
        study = r["study"]
        value = (
            series[k][-1]["objective"]
            if study == "toy"
            else checkpoints[k][5000]["full_val_ce"]
        )
        candidates[study, NAMES[r["method"]], r["learning_rate_or_peak"]].append(value)
    chosen = {}
    for study, method, _ in candidates:
        chosen[study, method] = min(
            (mean(v), lr)
            for (s, m, lr), v in candidates.items()
            if (s, m) == (study, method)
        )[1]
    for (study, m, lr), values in sorted(candidates.items()):
        out["tuning"].append(
            {
                "study": study,
                "method": m,
                "lr_or_peak": lr,
                "metric": "objective_3000" if study == "toy" else "full_val_ce_5000",
                "n": len(values),
                "mean_score": mean(values),
                "sd": stdev(values) if len(values) > 1 else None,
                "selected": (lr == chosen[study, m]),
            }
        )
    return chosen


def toy(runs, series, rates, out):
    pairs = defaultdict(dict)
    for k, r in runs.items():
        if r["phase"] != "shift" or r["method"] not in ("mix_1000", "mix_10000"):
            continue
        seq, meta = series[k], r["record"]
        m, seed, lr = NAMES[r["method"]], r["seed"], r["learning_rate_or_peak"]
        check(lr == rates["toy", m], "Unexpected toy learning rate")
        arm = "reset" if meta["reset_slow"] else "keep"
        row = {
            "method": m,
            "lr": lr,
            "seed": seed,
            "arm": arm,
            "endpoint": seq[-1]["objective"],
            "mean_log1p": mean(math.log1p(p["objective"]) for p in seq),
        }
        check(math.isclose(row["mean_log1p"], meta["mean_log1p_objective"]), k)
        pairs[m, lr, seed][arm] = (meta["parent"], seq[0]["objective"], row)
        out["toy_by_seed"].append(row)
    diffs = defaultdict(list)
    for (m, lr, seed), pair in sorted(pairs.items()):
        keep, reset = pair["keep"], pair["reset"]
        check(
            keep[:2] == reset[:2], f"Toy branches do not share a parent at seed {seed}"
        )
        for metric in ("endpoint", "mean_log1p"):
            diffs[m, lr, metric].append((keep[2][metric], reset[2][metric]))
    for (m, lr, metric), values in diffs.items():
        keep, reset = zip(*values)
        out["toy"].append(
            dict(
                method=m,
                lr=lr,
                metric=metric,
                keep_mean=mean(keep),
                reset_mean=mean(reset),
                difference="reset minus keep",
                **contrast([b - a for a, b in values]),
            )
        )


def confirmations(runs, series, checkpoints, rates, out):
    initial, thresholds = defaultdict(set), defaultdict(list)
    for k, r in runs.items():
        study = r["study"]
        if r["phase"] not in ("confirm", "long") or r["method"] not in NAMES:
            continue
        method, seed, lr = NAMES[r["method"]], r["seed"], r["learning_rate_or_peak"]
        fashion = study == "fashion"
        block = f"fashion_lr{lr}" if fashion else study
        key = {"study": block, "method": method, "seed": seed, "lr_or_peak": lr}
        seq, meta = series[k], r["record"]
        col, target = ("loss", 0.5) if fashion else ("val_loss", 5.0)
        hit = first_hit(seq, col, target)
        spikes = sum(q[col] > 1.2 * p[col] for p, q in zip(seq, seq[1:]))
        peak = max(seq, key=lambda p: p[col])
        if fashion:
            initial[block, seed].add((meta["initial_sha256"], meta["batches_sha256"]))
            final = seq[-1][col]
            acc, tail = 100 * seq[-1]["accuracy"], None
            check(hit == meta["target_step"] and spikes == meta["spikes"], k)
            out["quality_by_seed"].append(
                dict(**key, step=seq[-1]["step"], full_val_ce=final)
            )
            cuts = (0.4, 0.45, 0.5, 0.55, 0.6)
        else:
            check(lr == rates[study, method], f"Run does not use tuned rate: {k}")
            initial[block, seed].add(meta["initial_model_sha256"])
            for step, p in sorted(checkpoints[k].items()):
                out["quality_by_seed"].append(
                    dict(**key, step=step, full_val_ce=p["full_val_ce"])
                )
            final = checkpoints[k][seq[-1]["step"]]["full_val_ce"]
            acc, tail = None, residual_sd(seq)
            check(hit == meta["ce5_step"] and spikes == meta["spike_count"], k)
            check(
                math.isclose(tail, meta["last_1k_log_ce_residual_sd"], abs_tol=1e-12), k
            )
            cuts = (4.8, 5.0, 5.3, 6.0, 7.0)
            if study == LARGE:
                # Exploratory sensitivity, using the same evaluations at each cutoff.
                for pct in (10, 20, 30):
                    count = sum(
                        q[col] > (1 + pct / 100) * p[col] for p, q in zip(seq, seq[1:])
                    )
                    out["spike_sensitivity"].append(
                        dict(**key, increase_gt_pct=pct, count=count)
                    )
                for minutes in (5, 10, 15):
                    obs = max(
                        (p for p in seq if p["train_seconds"] <= minutes * 60),
                        key=lambda p: p["train_seconds"],
                    )
                    out["timing_by_seed"].append(
                        dict(
                            **key,
                            minutes=minutes,
                            step=obs["step"],
                            train_seconds=obs["train_seconds"],
                            diagnostic_ce=obs[col],
                        )
                    )
        for cutoff in cuts:
            thresholds[block, method, cutoff].append(first_hit(seq, col, cutoff))
        out["by_seed"].append(
            dict(
                **key,
                updates=seq[-1]["step"],
                full_val_ce=final,
                val_accuracy_pct=acc,
                target=target,
                target_step=hit,
                spikes_gt20=spikes,
                peak_step=peak["step"],
                peak_curve_ce=peak[col],
                late_log_ce_residual_sd=tail,
            )
        )
    check(
        all(len(v) == 1 for v in initial.values()),
        "Initialization mismatch within a seed",
    )
    for (block, m, cut), values in sorted(thresholds.items()):
        out["target_sensitivity"].append(
            dict(study=block, method=m, target=cut, **reached(values))
        )


def summarize(out):
    for (study, m), runs in sorted(group(out["by_seed"], "study", "method").items()):
        expected = SEEDS["fashion" if study.startswith("fashion") else study]
        check(
            sorted(r["seed"] for r in runs) == list(expected),
            f"Unexpected seeds for {study} {m}",
        )
        scores = [r["full_val_ce"] for r in runs]
        acc = [r["val_accuracy_pct"] for r in runs if r["val_accuracy_pct"] is not None]
        tail = [
            r["late_log_ce_residual_sd"]
            for r in runs
            if r["late_log_ce_residual_sd"] is not None
        ]
        out["main_results"].append(
            dict(
                study=study,
                method=m,
                lr_or_peak=runs[0]["lr_or_peak"],
                updates=runs[0]["updates"],
                mean_full_val_ce=mean(scores),
                sd_full_val_ce=stdev(scores),
                mean_val_accuracy_pct=mean(acc) if acc else None,
                target=runs[0]["target"],
                **reached([r["target_step"] for r in runs]),
                seeds_with_spikes=sum(r["spikes_gt20"] > 0 for r in runs),
                total_spikes=sum(r["spikes_gt20"] for r in runs),
                mean_late_log_ce_residual_sd=mean(tail) if tail else None,
            )
        )
    for (study, step), scores in sorted(
        group(out["quality_by_seed"], "study", "step").items()
    ):
        by_method = {
            m: {r["seed"]: r["full_val_ce"] for r in scores if r["method"] == m}
            for m in (A, S, L)
        }
        for m, ref in ((L, S), (S, A), (L, A)):
            x, y = by_method[m], by_method[ref]
            check(x.keys() == y.keys(), f"Unpaired seeds in {study} at {step}")
            diffs = [x[s] - y[s] for s in sorted(x)]
            if (study, step, m, ref) == (LARGE, 50000, L, S):
                for seed in sorted(x):
                    out["leave_one_out"].append(
                        {
                            "study": study,
                            "step": step,
                            "omitted_seed": seed,
                            "n_remaining": len(x) - 1,
                            "mean_long_minus_short": mean(
                                x[s] - y[s] for s in x if s != seed
                            ),
                        }
                    )
            out["paired_ce"].append(
                dict(
                    study=study,
                    step=step,
                    method=m,
                    reference=ref,
                    mean_method=mean(x.values()),
                    mean_reference=mean(y.values()),
                    **contrast(diffs),
                )
            )
    for (minutes, m), rows_ in sorted(
        group(out["timing_by_seed"], "minutes", "method").items()
    ):
        out["timing"].append(
            {
                "minutes": minutes,
                "method": m,
                "n": len(rows_),
                "mean_diagnostic_ce": mean(r["diagnostic_ce"] for r in rows_),
            }
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).resolve().parent / "results"
    )
    args = parser.parse_args()
    out = defaultdict(list)
    runs, series, checkpoints = read_evidence()
    rates = learning_rates(runs, series, checkpoints, out)
    toy(runs, series, rates, out)
    confirmations(runs, series, checkpoints, rates, out)
    summarize(out)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, records in out.items():
        with (args.output / (name + ".csv")).open(
            "w", encoding="utf8", newline=""
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    print(
        f"Verified {len(runs)} registry entries. Wrote {len(out)} tables to {args.output}."
    )
    print((args.output / "main_results.csv").read_text(encoding="utf8"))


if __name__ == "__main__":
    main()
