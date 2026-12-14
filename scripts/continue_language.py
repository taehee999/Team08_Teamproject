#!/usr/bin/env python3
"""Continue immutable AdamW checkpoints at their terminal LR; never replay updates."""
import argparse
import copy
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from scripts.run_language import run_job, source_hashes, hardware, json_write, csv_write, job_id
from scripts.run_language_lr import endpoint, validate_reuse
from src.experiment_registry import Registry, scientific_identity

ORDER_SEED = 2026111907


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_sha(value):
    h = hashlib.sha256()
    def add(x):
        if isinstance(x, torch.Tensor):
            y = x.detach().cpu().contiguous()
            h.update(str((str(y.dtype), tuple(y.shape))).encode()); h.update(y.numpy().tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=str): h.update(repr(k).encode()); add(x[k])
        elif isinstance(x, (list, tuple)):
            for v in x: add(v)
        else: h.update(repr(x).encode())
    add(value)
    return h.hexdigest()


def model_sha(state):
    h = hashlib.sha256()
    for name, value in state.items():
        h.update(name.encode()); h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def fingerprint(cfg, job, dm):
    return hashlib.sha256(json.dumps(dict(config=cfg, job=job, data=dm['artifacts_sha256'], source=source_hashes()), sort_keys=True).encode()).hexdigest()


def recipe(parent, target):
    m = json.loads((parent/'manifest.json').read_text())
    c = torch.load(parent/'checkpoint.pt', map_location='cpu', weights_only=True)
    assert (parent/'COMPLETE').exists() and m['status'] == 'complete'
    assert c['fingerprint'] == m['fingerprint'] and c['step'] == m['finished_step'] == m['config']['steps']
    assert c['step'] < target and m['job']['method']['kind'] == 'adamw'
    assert all(int(v['step']) == c['step'] for v in c['optimizer']['state'].values())
    assert all(torch.isfinite(v).all() for v in c['model'].values())
    assert model_sha(c['model']) == m['final_model_sha256']
    rates = {float(g['lr']) for g in c['optimizer']['param_groups']}
    assert len(rates) == 1
    rate = rates.pop()
    assert math.isclose(rate, m['job']['lr']*m['config']['lr_floor_ratio'], rel_tol=1e-12)
    cfg = copy.deepcopy(m['config']); job = copy.deepcopy(m['job']); job['lr'] = rate
    cfg.update(steps=target, warmup_steps=0, lr_floor_ratio=1., methods=[job['method']], seeds=[job['seed']],
               learning_rates=[rate], purpose='Stage 7 continuation: preserve model and both AdamW moments; hold terminal learning rate')
    cfg['continuation'] = dict(policy='hold_terminal_lr', parent_step=c['step'], parent_checkpoint_sha256=sha(parent/'checkpoint.pt'),
        parent_fingerprint=m['fingerprint'], parent_model_sha256=m['final_model_sha256'], parent_optimizer_sha256=tree_sha(c['optimizer']),
        controller_sha256=sha(__file__))
    lineage = dict(parent_path=str(parent), parent_manifest_sha256=sha(parent/'manifest.json'), parent_config=m['config'],
        parent_job=m['job'], parent_step=c['step'], parent_train_seconds=c['train_seconds'],
        inherited_model_sha256=model_sha(c['model']), inherited_optimizer_sha256=tree_sha(c['optimizer']),
        parent_checkpoint_sha256=cfg['continuation']['parent_checkpoint_sha256'], initial_model_sha256=m['initial_model_sha256'])
    return cfg, job, lineage


def bootstrap(parent, out, cfg, job, dm):
    """Copy state into a distinct child identity; parent bytes are never modified."""
    fp = fingerprint(cfg, job, dm)
    if (out/'checkpoint.pt').exists():
        c = torch.load(out/'checkpoint.pt', map_location='cpu', weights_only=True)
        assert c['fingerprint'] == fp
        if (out/'manifest.json').exists(): return
        assert c['step']==cfg['continuation']['parent_step'], 'Missing active-run manifest requires inspection'
    else:
        if (out/'manifest.json').exists():
            raise ValueError('A child manifest exists without its checkpoint; restore it rather than restarting')
        c = torch.load(parent/'checkpoint.pt', map_location='cpu', weights_only=True)
    assert sha(parent/'checkpoint.pt') == cfg['continuation']['parent_checkpoint_sha256']
    before = (model_sha(c['model']), tree_sha(c['optimizer']), c['step'])
    c['fingerprint'] = fp
    out.mkdir(parents=True, exist_ok=True)
    temp = out/'checkpoint.tmp'; torch.save(c, temp); temp.replace(out/'checkpoint.pt')
    # The original sampling function takes the GLOBAL update number, so loading step=5000
    # automatically starts with update 5001 and retains the exact future token stream.
    m = json.loads((parent/'manifest.json').read_text())
    m.update(config=cfg, job=job, fingerprint=fp, status='partial', purpose=cfg['purpose'])
    json_write(out/'manifest.json', m); csv_write(out/'metrics.csv', c['rows'])
    shutil.copytree(parent/'source', out/'source', dirs_exist_ok=True)
    check = torch.load(out/'checkpoint.pt', map_location='cpu', weights_only=True)
    assert before == (model_sha(check['model']), tree_sha(check['optimizer']), check['step'])
    json_write(out/'bootstrap_verification.json', dict(status='passed',parent_checkpoint_sha256=sha(parent/'checkpoint.pt'),
        reused_step=check['step'],model_sha256=before[0],optimizer_sha256=before[1],training_updates_executed=0))


def recover_metadata(out, cfg):
    """Recover derived metadata from the atomic checkpoint, including finalization."""
    c = torch.load(out/'checkpoint.pt', map_location='cpu', weights_only=True)
    m = json.loads((out/'manifest.json').read_text()); assert c['fingerprint'] == m['fingerprint']
    if m.get('finished_step') == c['step'] and (c['step'] != cfg['steps'] or (out/'COMPLETE').exists() or (out/'FAILED').exists()):
        return c['step']
    assert all(torch.isfinite(v).all() for v in c['model'].values()), 'Preserve nonfinite state for inspection'
    history = out/'metadata_history'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'); history.mkdir(parents=True)
    shutil.copyfile(out/'manifest.json', history/'manifest_before.json')
    if (out/'metrics.csv').exists(): shutil.copyfile(out/'metrics.csv',history/'metrics_before.csv')
    complete = c['step'] == cfg['steps']
    if complete: assert c['rows'][-1]['step'] == c['step'] and math.isfinite(c['rows'][-1]['val_loss'])
    m.update(finished_step=c['step'], status='complete' if complete else 'partial',failure_reason=None,
        train_seconds=c['train_seconds'],segments=c['segments'],final_model_sha256=model_sha(c['model']),mixed_hardware=False)
    csv_write(out/'metrics.csv',c['rows']);json_write(out/'manifest.json',m)
    if complete:(out/'COMPLETE').write_text('Atomic final checkpoint recovered without retraining\n')
    json_write(history/'recovery.json',dict(step=c['step'],training_updates_executed=0,checkpoint_sha256=sha(out/'checkpoint.pt')))
    return c['step']


def snapshot(source, step):
    dest = source/'milestones'/f'step_{step}'
    if (dest/'SNAPSHOT_COMPLETE').exists(): return dest
    if dest.exists():
        # A rename may have completed immediately before interruption.
        assert sha(dest/'checkpoint.pt') == sha(source/'checkpoint.pt')
    else:
        temp=dest.with_name(dest.name+'.tmp');temp.mkdir(parents=True,exist_ok=True)
        for name in ['checkpoint.pt','manifest.json','metrics.csv','lineage.json','bootstrap_verification.json','COMPLETE','FAILED']:
            if (source/name).exists():shutil.copyfile(source/name,temp/name)
        shutil.copytree(source/'source',temp/'source',dirs_exist_ok=True);temp.rename(dest)
    (dest/'SNAPSHOT_COMPLETE').write_text('Immutable continuation observation\n')
    return dest
