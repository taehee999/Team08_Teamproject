"""Reproducible CPU experiments; the primary optimizer is bias-corrected EMA-SGD."""
import csv
import hashlib
import importlib.metadata
import itertools
import json
import os
import platform
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits


class Momentum:
    def __init__(self, shape, beta, mode="ema_bc"):
        if not 0 <= beta < 1 or mode not in ("ema_bc", "ema_raw", "sum", "sum_scaled"):
            raise ValueError("Invalid beta or momentum mode")
        self.beta, self.mode, self.t = beta, mode, 0
        self.m = np.zeros(shape, dtype=np.float64)

    def direction(self, gradient):
        self.t += 1
        b = self.beta
        self.m = b * self.m + (1 if self.mode.startswith("sum") else 1-b) * gradient
        if self.mode == "ema_bc":
            return self.m / (1-b**self.t)
        if self.mode == "sum_scaled":
            return (1-b) * self.m
        return self.m.copy()


class MLP:
    """64 -> hidden ReLU -> 10, float64, no dropout/decay/augmentation."""
    def __init__(self, seed, hidden=32):
        self.hidden = hidden
        rng = np.random.default_rng(seed)
        self.theta = np.concatenate([rng.normal(0, np.sqrt(2/64), (64, hidden)).ravel(),
                                     np.zeros(hidden),
                                     rng.normal(0, np.sqrt(2/hidden), (hidden, 10)).ravel(),
                                     np.zeros(10)])

    def unpack(self):
        h = self.hidden
        a, b, c = 64*h, 65*h, 75*h
        return self.theta[:a].reshape(64,h), self.theta[a:b], self.theta[b:c].reshape(h,10), self.theta[c:]

    def loss_grad(self, x, y, gradient=True):
        w1,b1,w2,b2 = self.unpack()
        z = x@w1+b1
        hidden = np.maximum(z, 0)
        scores = hidden@w2+b2
        scores -= scores.max(axis=1, keepdims=True)
        logp = scores - np.log(np.exp(scores).sum(axis=1, keepdims=True))
        loss = -logp[np.arange(len(y)), y].mean()
        accuracy = (scores.argmax(axis=1) == y).mean()
        if not gradient:
            return float(loss), float(accuracy)
        ds = np.exp(logp)
        ds[np.arange(len(y)), y] -= 1
        ds /= len(y)
        dh = (ds@w2.T)*(z>0)
        g = np.concatenate([(x.T@dh).ravel(), dh.sum(axis=0),
                             (hidden.T@ds).ravel(), ds.sum(axis=0)])
        return float(loss), g


def digits_data():
    data = load_digits()
    ids = np.arange(len(data.target))
    trainval, test = train_test_split(ids, test_size=.2, stratify=data.target, random_state=2026)
    train, val = train_test_split(trainval, test_size=.25, stratify=data.target[trainval], random_state=2026)
    x = data.data.astype(np.float64)/16.0
    return x, data.target, {"train":train, "val":val, "test":test}


def first_sustained(rows, threshold, patience, start=0):
    eligible = [r for r in rows if r["step"] >= start]
    for i in range(len(eligible)-patience+1):
        block = eligible[i:i+patience]
        if all(np.isfinite(r["loss"]) and r["loss"] <= threshold for r in block):
            # Report first observed crossing; confirmation requires subsequent evaluations.
            return block[0]["step"]-start, block[0]["train_seconds"]
    return None, None


def tail_wobble(rows):
    valid = [r for r in rows if np.isfinite(r["loss"]) and r["loss"] > 0]
    tail = valid[-max(5, int(len(valid)*.2)):]
    if len(tail) < 5:
        return None
    xs = np.array([r["step"] for r in tail], dtype=float)
    ys = np.log([r["loss"] for r in tail])
    return float(np.std(ys-np.polyval(np.polyfit(xs,ys,1),xs)))


def run_one(task, beta, lr, seed, mode, spec, out, evaluate_test=False):
    is_digits = task == "digits"
    if is_digits:
        x,y,split = digits_data()
        model = MLP(seed, spec.get("hidden",32))
        theta = model.theta
        rng = np.random.default_rng(seed+10000)
        # Precompute identical with-replacement minibatches for every beta/lr/mode at a seed.
        batches = rng.choice(split["train"], size=(spec["steps"],spec["batch_size"]))
    else:
        theta = np.array([4.,4.])
        eigen = np.array([1.,spec.get("condition",50.)])
        noise = np.random.default_rng(seed+10000).normal(0,spec["noise"],(spec["steps"],2))
    optimizer = Momentum(theta.shape,beta,mode)
    elapsed = 0.
    rows = []
    reason = ""
    shift = spec.get("shift_step",0) if task == "shifted" else 0
    start_time = time.perf_counter()
    for t in range(spec["steps"]+1):
        center = np.array([-4.,-4.]) if shift and t >= shift else np.zeros(2)
        if t % spec["eval_every"] == 0 or t == spec["steps"]:
            if is_digits:
                loss,accuracy = model.loss_grad(x[split["val"]],y[split["val"]],False)
                train_loss,_ = model.loss_grad(x[split["train"]],y[split["train"]],False)
            else:
                loss = float(.5*np.sum(eigen*(theta-center)**2))
                accuracy,train_loss = None,loss
            rows.append(dict(step=t,loss=loss,accuracy=accuracy,train_loss=train_loss,
                             train_seconds=elapsed,update_norm=0. if t==0 else update_norm,
                             grad_norm=0. if t==0 else grad_norm,
                             alignment=None if t==0 else alignment,
                             x0=float(theta[0]),x1=float(theta[1])))
            if not np.isfinite(loss) or loss > 1e6:
                reason = "nonfinite_or_loss_above_1e6"
                break
        if t == spec["steps"]:
            break
        tick = time.perf_counter()
        if is_digits:
            batch = batches[t]
            _,g = model.loss_grad(x[batch],y[batch])
        else:
            g = eigen*(theta-center)+noise[t]
        direction = optimizer.direction(g)
        grad_norm, dnorm = float(np.linalg.norm(g)),float(np.linalg.norm(direction))
        alignment = float(np.dot(g,direction)/(grad_norm*dnorm)) if grad_norm*dnorm>0 else None
        update_norm = lr*dnorm
        theta -= lr*direction
        elapsed += time.perf_counter()-tick
        if not np.all(np.isfinite(theta)) or np.linalg.norm(theta)>1e8:
            reason = "nonfinite_or_parameter_norm_above_1e8"
            break
    success = not reason and rows[-1]["step"] == spec["steps"]
    hit,hit_seconds = first_sustained(rows,spec["threshold"],spec["patience"])
    # Initial convergence only uses pre-shift measurements; adaptation is recorded separately.
    if shift:
        hit,hit_seconds = first_sustained([r for r in rows if r["step"]<shift],spec["threshold"],spec["patience"])
    recovery,_ = first_sustained(rows,spec["threshold"],spec["patience"],shift) if shift else (None,None)
    ident = f"{task}_{mode}_b{beta:g}_lr{lr:g}_s{seed}"
    with (out/"runs"/(ident+".csv")).open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    test_loss,test_acc = None,None
    if is_digits and success:
        np.savez_compressed(out/"checkpoints"/(ident+".npz"),theta=theta)
        if evaluate_test:
            test_loss,test_acc = model.loss_grad(x[split["test"]],y[split["test"]],False)
    return dict(run_id=ident,task=task,mode=mode,beta=beta,memory=1/(1-beta),lr=lr,seed=seed,
                steps=spec["steps"],observed_step=rows[-1]["step"],status="ok" if success else "diverged",
                failure_reason=reason,final_loss=rows[-1]["loss"] if success else None,
                final_accuracy=rows[-1]["accuracy"] if success else None,
                target_step=hit,target_train_seconds=hit_seconds,recovery_step=recovery,
                tail_log_residual_sd=tail_wobble(rows) if success else None,
                train_seconds=elapsed,wall_seconds=time.perf_counter()-start_time,
                test_loss=test_loss,test_accuracy=test_acc)


def choose_learning_rates(summaries):
    selected = {}
    groups = sorted(set((s["task"],s["mode"],s["beta"]) for s in summaries))
    for task,mode,beta in groups:
        by_lr = {}
        for s in summaries:
            if (s["task"],s["mode"],s["beta"]) == (task,mode,beta):
                by_lr.setdefault(s["lr"],[]).append(s)
        scores = {lr: float(np.mean([s["final_loss"] for s in ss]))
                  for lr,ss in by_lr.items() if all(s["status"]=="ok" for s in ss)}
        if scores:
            best = min(scores,key=lambda lr:(scores[lr],lr))
            selected[f"{task}|{mode}|{beta:g}"] = best
    return selected


def run(config_path,out,selection_path=None,dry_run=False,runner=run_one,split_override=None,extra_metadata=None):
    cfg = json.loads(Path(config_path).read_text())
    selection = json.loads(Path(selection_path).read_text())["selected_lrs"] if selection_path else None
    if cfg.get("requires_selection") and selection is None:
        raise ValueError("This confirmation config requires --selection from tuning")
    if cfg.get("evaluate_test") and (selection is None or cfg.get("phase")!="confirmation"):
        raise ValueError("Test evaluation is only allowed for preselected confirmation runs")
    jobs=[]
    for task,spec in cfg["tasks"].items():
        for beta,seed,mode in itertools.product(cfg["betas"],cfg["seeds"],cfg["modes"]):
            key=f"{task}|{mode}|{beta:g}"
            if selection is not None and key not in selection:
                raise ValueError(f"No stable selected learning rate for {key}")
            lrs=[selection[key]] if selection is not None else spec["lrs"]
            jobs.extend((task,beta,lr,seed,mode,spec) for lr in lrs)
    if selection_path:
        source=json.loads(Path(selection_path).read_text())
        if set(source["tuning_seeds"]) & set(cfg["seeds"]):
            raise ValueError("Confirmation seeds must differ from tuning seeds")
        if source["split_seed"] != 2026:
            raise ValueError("Data split mismatch")
        # Preserve equal training/evaluation budgets and the exact optimizer in confirmation.
        for task,spec in cfg["tasks"].items():
            previous=source["task_specs"][task]
            for k in set(spec)|set(previous):
                if k!="lrs" and spec.get(k)!=previous.get(k):
                    raise ValueError(f"Tuning/confirmation spec mismatch: {task}.{k}")
    print(f"{cfg['phase']}: {len(jobs)} runs; {sum(j[-1]['steps'] for j in jobs):,} maximum updates",flush=True)
    if dry_run:
        return
    out=Path(out); out.mkdir(parents=True,exist_ok=False)
    (out/"runs").mkdir(); (out/"checkpoints").mkdir()
    if split_override is None:
        _,_,split=digits_data()
    else:
        split=split_override
    split_json={k:v.tolist() for k,v in split.items()}
    (out/"split_indices.json").write_text(json.dumps(split_json))
    root=Path(__file__).parents[1]
    source_files=sorted((root/'src').glob('*.py'))+sorted((root/'scripts').glob('*.py'))
    (out/'source').mkdir()
    for p in source_files:
        dest=out/'source'/p.relative_to(root);dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,dest)
    manifest=dict(config=cfg,created_utc=datetime.now(timezone.utc).isoformat(),
                  python=platform.python_version(),platform=platform.platform(),machine=platform.machine(),
                  packages={p:importlib.metadata.version(p) for p in ["numpy","scikit-learn","matplotlib","threadpoolctl"]},
                  source_sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
                  split_seed=2026,split_sizes={k:len(v) for k,v in split.items()},
                  split_sha256=hashlib.sha256(json.dumps(split_json,sort_keys=True).encode()).hexdigest(),
                  selection=json.loads(Path(selection_path).read_text()) if selection_path else None,
                  cpu_threads=1,run_order_seed=817)
    manifest.update(extra_metadata or {})
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    np.random.default_rng(817).shuffle(jobs)
    summaries=[]
    with threadpool_limits(limits=1):
        for i,job in enumerate(jobs,1):
            with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
                s=runner(*job,out,evaluate_test=cfg.get("evaluate_test",False))
            summaries.append(s)
            # Flush each completed run so a failed session retains completed work.
            with (out/"summary.csv").open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=s.keys()); w.writeheader(); w.writerows(summaries)
            print(f"  {i}/{len(jobs)} complete: {s['run_id']} | {s['status']} | "
                  f"loss={s['final_loss']} | {s['wall_seconds']:.1f}s",flush=True)
    (out/"selection.json").write_text(json.dumps(dict(
        selected_lrs=choose_learning_rates(summaries),tuning_seeds=cfg["seeds"],split_seed=2026,
        task_specs=cfg["tasks"],phase=cfg["phase"],data_identity=(extra_metadata or {}).get('data_identity'),
        rule="Lowest mean final validation/objective loss; all tuning runs must be stable; tie -> smaller LR",
        note="Pilot selections are exploratory; full confirmation requires matching budgets."),indent=2))
    (out/"COMPLETE").write_text(f"{len(jobs)} runs completed\n")
    print(f"Saved {out}",flush=True)
