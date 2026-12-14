"""Portable entry point for both report protocols. Prints the plan unless --execute is set."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from scripts.run_language import run_job, hardware, json_write, job_id, sha, source_hashes
from scripts.run_language_lr import choose_rates, endpoint
from scripts.run_ademamix_medium import continuation_recipe
from scripts.continue_language import bootstrap, recover_metadata


def read(path):
    return json.loads(path.read_text())


def verified_data(data):
    if not (data / "COMPLETE").exists():
        raise ValueError("Run scripts/prepare_language_data.py --allow-download first.")
    dm = read(data / "manifest.json")
    ref = read(ROOT / "configs/text_dataset.json")
    for field in ("dataset", "revision", "source_files_sha256", "token_counts", "vocab_size"):
        if dm[field] != ref[field]:
            raise ValueError("Corpus mismatch: " + field)
    for name, value in dm["artifacts_sha256"].items():
        if sha(data / name) != value:
            raise ValueError("Corpus file changed: " + name)
    # SentencePiece model metadata can embed the temporary local training path.
    for name in ("train.bin", "val.bin", "test.bin", "document_hashes.json", "tokenizer.vocab"):
        if dm["artifacts_sha256"][name] != ref["artifacts_sha256"][name]:
            raise ValueError("Prepared data differ from the reported corpus: " + name)
    return dm


class Pause(Exception):
    """Budget exhausted before the next required update."""


class Study:
    def __init__(self, plan, out, data, dm, device, budget):
        self.plan, self.out, self.data, self.dm = plan, out, data, dm
        self.device, self.remaining = device, budget

    def observe(self, dest, cfg, job, step, original_lr):
        # Save full-validation metrics before advancing. Never replay completed steps.
        saved = dest / f"full_{step}.json"
        if saved.exists():
            return read(saved)
        if (dest / "checkpoint.pt").exists() and not (dest / "FAILED").exists():
            done = recover_metadata(dest, cfg)
        elif (dest / "manifest.json").exists() and not (dest / "FAILED").exists():
            raise RuntimeError(f"Missing checkpoint in {dest}. Inspect before starting another run.")
        else:
            done = 0
        if done > step:
            raise RuntimeError("A required earlier measurement is missing: " + str(saved))
        if done < step and not (dest / "FAILED").exists():
            allowance = step - done
            if self.remaining is not None:
                allowance = min(allowance, self.remaining)
            if allowance <= 0:
                raise Pause
            used = run_job(cfg, job, self.dm, self.data, dest, self.device,
                           resume=dest.exists(), budget=allowance)
            if self.remaining is not None:
                self.remaining -= used
        m = read(dest / "manifest.json")
        if m["finished_step"] != step and not (dest / "FAILED").exists():
            raise Pause
        result = endpoint(dest, self.data, self.dm, self.device,
                          dest / f"evaluation_{step}.json", allow_partial=True)
        row = dict(method=job["method"]["name"], seed=job["seed"], lr=original_lr,
                   step=m["finished_step"], requested_step=step,
                   initial_model_sha256=m["initial_model_sha256"],
                   path=str(dest.relative_to(self.out)), **result)
        json_write(saved, row)
        return row

    def search(self):
        p, cfg = self.plan, self.plan["training"]
        rows, rates = [], {}
        for method in cfg["methods"]:
            name = method["name"]
            grid = p["search_grid"][name]
            for lr in grid:
                for seed in cfg["seeds"]:
                    job = dict(method=method, lr=lr, seed=seed)
                    folder = self.out / "tune" / job_id(job)
                    rows.append(self.observe(folder, cfg, job, cfg["steps"], lr))
                    json_write(self.out / "tuning.json", rows)
            winner = choose_rates(rows, [method], grid, cfg["seeds"])["choices"][name]
            rates[name] = winner["lr"]
        return rates

    def confirm(self, rates):
        p, points = self.plan, self.plan["full_validation_steps"]
        rows = []
        for seed in p["confirmation_seeds"]:
            paired = set()
            for method in p["training"]["methods"]:
                lr = rates[method["name"]]
                job = dict(method=method, lr=lr, seed=seed)
                base = self.out / "confirm" / job_id(job)
                cfg = dict(p["training"], steps=points[0] if p["extend_at_floor"] else points[-1],
                           methods=[method], seeds=[seed], learning_rates=[lr])
                dest = base
                for i, step in enumerate(points):
                    if i == 1 and p["extend_at_floor"]:
                        # Preserve the 5k model, all optimizer buffers and global step.
                        cfg, job, lineage = continuation_recipe(base, points[-1])
                        dest = base / "continuation"
                        bootstrap(base, dest, cfg, job, self.dm)
                        json_write(dest / "lineage.json", lineage)
                    row = self.observe(dest, cfg, job, step, lr)
                    paired.add(row["initial_model_sha256"])
                    rows.append(row)
                    json_write(self.out / "confirmation.json", rows)
                    if row["status"] != "complete":
                        break
            if len(paired) != 1:
                raise RuntimeError(f"Initialization mismatch for seed {seed}")
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=["small", "large"])
    parser.add_argument("--search", action="store_true", help="Repeat tuning before confirmation.")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--max-new-steps", type=int, help="Cap the total new updates for this call.")
    parser.add_argument("--data", type=Path, default=ROOT / "data/language_rpv2_8k")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.max_new_steps is not None and args.max_new_steps < 1:
        parser.error("--max-new-steps must be positive")
    if not __debug__:
        parser.error("Run without Python's -O option so integrity checks remain enabled.")
    plan = read(ROOT / "configs" / f"lm_{args.size}.json")
    out = (args.out or ROOT / "runs" / (args.size + ("_search" if args.search else "_reported"))).resolve()
    cfg = plan["training"]
    nt = sum(map(len, plan["search_grid"].values())) * len(cfg["seeds"]) if args.search else 0
    nc = len(cfg["methods"]) * len(plan["confirmation_seeds"])
    total = nt * cfg["steps"] + nc * plan["full_validation_steps"][-1]
    print(f"{nt} tuning runs, {nc} confirmation runs. Up to {total:,} total updates. Output: {out}")
    if not args.execute:
        print("Plan only. Pass --execute to start or resume.")
        return
    dm = verified_data(args.data)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=args.device == "mps")
    torch.backends.cudnn.benchmark = False
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = dict(plan=plan, search=args.search, data=dm["artifacts_sha256"],
                        hardware=hardware(args.device), training=source_hashes(),
                        controller={p.name: sha(p) for p in (ROOT / "scripts").glob("*.py")})
        stamp = out / "plan.json"
        if stamp.exists() and read(stamp) != identity:
            raise ValueError("Changed settings, data, code or hardware. Use a fresh --out.")
        json_write(stamp, identity)
        study = Study(plan, out, args.data, dm, args.device, args.max_new_steps)
        try:
            rates = study.search() if args.search else plan["reported_peak_rates"]
            json_write(out / "selected_rates.json", rates)
            rows = study.confirm(rates)
        except Pause:
            print("Saved progress. Repeat this command to continue.")
            return
        failures = sum(r["status"] != "complete" for r in rows)
        print(f"Finished. Inspect confirmation.json. Failed confirmation runs: {failures}.")


if __name__ == "__main__":
    main()
