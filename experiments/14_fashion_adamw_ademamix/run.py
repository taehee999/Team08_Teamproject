"""Paired Fashion-MNIST comparison. Run from the project using its Python environment."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.experiment import first_sustained
from src.language_model import make_optimizer
from src.shift_experiment import continuation_batches, load_training_data, sha256_file, tensor_hash, write_csv
from src.torch_backend import model_factory, TorchRunner


def write_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    temp.replace(path)


def run_one(folder, cfg, spec, lr, seed, data, evaluator, device):
    result_file = folder / 'result.json'
    cp_file = folder / 'checkpoint.pt'
    if result_file.exists():
        result = json.loads(result_file.read_text())
        if result['checkpoint_sha256'] != sha256_file(cp_file) or result['metrics_sha256'] != sha256_file(folder / 'metrics.csv'):
            raise ValueError(f'Saved run failed integrity check: {folder}')
        return result
    folder.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    model = model_factory().to(device)
    init_hash = tensor_hash(model.state_dict())
    opt = make_optimizer(model, spec, lr, cfg['weight_decay'], cfg['steps'])
    x,y = data['train']
    batch_ids = continuation_batches(seed, len(y), 0, cfg['steps'], cfg['batch_size'])
    batch_hash = hashlib.sha256(batch_ids.tobytes()).hexdigest()
    indices = torch.from_numpy(batch_ids).to(device)
    rows = []
    start = 0
    if cp_file.exists():
        state = torch.load(cp_file, map_location=device, weights_only=True)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        rows = state['metrics']
        start = state['step']
    for step in range(start, cfg['steps'] + 1):
        if step % cfg['eval_every'] == 0 or step == cfg['steps']:
            if not rows or rows[-1]['step'] != step:
                ce, acc = evaluator.evaluate(model, 'val')
                rows.append(dict(step=step, loss=ce, accuracy=acc))
            failed = not np.isfinite(rows[-1]['loss'])
            if step % cfg['checkpoint_every'] == 0 or step == cfg['steps'] or failed:
                temp = cp_file.with_suffix('.tmp')
                torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), metrics=rows, step=step), temp)
                temp.replace(cp_file)
            if failed or step == cfg['steps']:
                break
        model.train()
        idx = indices[step]
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(x[idx].float() / 255.), y[idx]).backward()
        opt.step()
    write_csv(folder / 'metrics.csv', rows)
    # first_sustained also supports time-to-target, which is not measured here.
    hit, _ = first_sustained([dict(row, train_seconds=None) for row in rows],
                             cfg['target_ce'], cfg['target_patience'])
    result = dict(method=spec['name'], lr=lr, seed=seed, step=rows[-1]['step'],
                  status='failed' if failed else 'complete', initial_sha256=init_hash,
                  batches_sha256=batch_hash, ce=None if failed else rows[-1]['loss'],
                  accuracy=None if failed else rows[-1]['accuracy'], target_step=hit,
                  spikes=sum(int(b['loss'] > 1.2*a['loss']) for a,b in zip(rows,rows[1:])),
                  metrics_sha256=sha256_file(folder / 'metrics.csv'), checkpoint_sha256=sha256_file(cp_file))
    write_json(result_file, result)
    return result


def execute(args, folder):
    cfg = json.loads((HERE / 'config.json').read_text())
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    if device.type == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable')
    source_files = [HERE / 'run.py', HERE / 'config.json', *[ROOT / 'src' / name for name in (
        'torch_backend.py', 'language_model.py', 'experiment.py', 'shift_experiment.py', 'vendor/ademamix/ademamix.py')]]
    hashes = {str(p.relative_to(ROOT)): sha256_file(p) for p in source_files}
    parent = ROOT / cfg['dataset_parent']
    hf_cache = Path(os.environ.get('HF_HOME', str(ROOT / '.cache/huggingface')))
    data, _, identity, provenance = load_training_data(parent, hf_cache, args.allow_download)
    manifest = dict(config=cfg, data_identity=identity, provenance=provenance,
                    source_sha256=hashes, torch_version=str(torch.__version__),
                    device=str(device), platform=platform.platform(), test_evaluated=False)
    manifest_file = folder / 'manifest.json'
    if manifest_file.exists() and json.loads(manifest_file.read_text()) != manifest:
        raise ValueError('Configuration, data, code or device changed. Use a distinct --out.')
    for p in source_files:
        dest = folder / 'source' / p.relative_to(ROOT)
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
    write_json(manifest_file, manifest)
    data = {split: (images.to(device), labels.to(device)) for split,(images,labels) in data.items()}
    evaluator = TorchRunner(data, device)
    results = []
    for lr in cfg['learning_rates']:
        for i, seed in enumerate(cfg['seeds']):
            methods = cfg['methods']
            offset = i % len(methods)
            for method in methods[offset:] + methods[:offset]:
                job = f"{method['name']}_lr{lr}_s{seed}"
                result = run_one(folder / job, cfg, method, lr, seed, data, evaluator, device)
                results.append(result)
                print(f"{len(results):02d} {job}  {result['status']}  CE={result['ce']}  target={result['target_step']}", flush=True)
    for seed in cfg['seeds']:
        paired = {(r['initial_sha256'], r['batches_sha256']) for r in results if r['seed'] == seed}
        if len(paired) != 1:
            raise ValueError(f'Pairing mismatch at seed {seed}')
    temp = folder / 'summary.tmp'
    write_csv(temp, results)
    temp.replace(folder / 'summary.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['mps','cuda','cpu'], default='cpu')
    parser.add_argument('--out', type=Path, default=ROOT / 'results/fashion_adamw_ademamix_01')
    parser.add_argument('--allow-download', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, args.out)
