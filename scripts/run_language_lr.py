#!/usr/bin/env python3
"""Equal-budget LR search followed by fresh-seed confirmation, with resume."""
import argparse
import copy
import gc
import hashlib
import json
import math
import os
import shutil
from pathlib import Path
import sys
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from src.language_model import CausalLM,evaluate
from scripts.run_language import run_job,jobs,job_id,source_hashes,state_hash,hardware,json_write
from src.experiment_registry import Registry,scientific_identity

ORDER_SEED=2026111906

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def choose_rates(records,methods,rates,seeds):
    """No survivor-only selection: every seed must complete with a finite CE."""
    choices={};groups=[]
    for method in methods:
        eligible=[]
        for lr in rates:
            rs=[r for r in records if r['method']==method['name'] and r['lr']==lr]
            good=[r for r in rs if r['status']=='complete' and r.get('full_val_ce') is not None and math.isfinite(r['full_val_ce'])]
            ok=len(good)==len(seeds) and {r['seed'] for r in good}==set(seeds)
            mean=float(np.mean([r['full_val_ce'] for r in good])) if good else None
            row=dict(method=method['name'],beta1=method['beta1'],lr=lr,n_expected=len(seeds),
                n_complete=len(good),eligible=ok,mean_ce_completed_only=mean,
                sd_ce_completed_only=float(np.std([r['full_val_ce'] for r in good],ddof=1)) if len(good)>1 else None)
            groups.append(row)
            if ok:eligible.append(row)
        if not eligible:raise ValueError('No all-seed finite candidate for '+method['name'])
        winner=min(eligible,key=lambda r:(r['mean_ce_completed_only'],r['lr']))
        choices[method['name']]=dict(lr=winner['lr'],selection_mean_ce=winner['mean_ce_completed_only'],
            boundary=winner['lr'] in [min(rates),max(rates)])
    return dict(rule='Lowest mean full-validation CE among all-seed complete candidates; ties use lower LR',
                choices=choices,groups=groups)

def validate_reuse(path,cfg,job,dm,extended):
    m=json.loads((path/'manifest.json').read_text())
    assert (path/'COMPLETE').exists() and m['finished_step']==cfg['steps']
    assert m['job']==job and m['source_sha256']==source_hashes()
    assert m['data_identity']['artifacts_sha256']==dm['artifacts_sha256']
    for key in cfg:
        if key not in ['purpose','methods','seeds','learning_rates']:
            assert m['config'][key]==cfg[key],f'Reused run differs in {key}'
    r=next(r for r in extended['rows'] if r['suite']==path.parent.name and r['run_id']==path.name)
    assert r['checkpoint_fingerprint']==m['fingerprint'] and extended['val_sha256']==dm['artifacts_sha256']['val.bin']
    assert r['evaluated_targets']==((dm['token_counts']['val']-1)//cfg['model']['context'])*cfg['model']['context']
    return m,r

def run_cached(registry,cfg,job,dm,data,suggested,device,resume,budget):
    key,identity=scientific_identity(cfg,job,dm['artifacts_sha256'],source_hashes(),hardware(device))
    previous=registry.lookup(key)
    if previous and previous['status'] in ['complete','failed']:
        registry.use(key,'reused_without_training');return Path(previous['path']),0
    if previous and previous['status']=='unknown_in_progress':
        raise RuntimeError('An untracked run may still be active; inspect it instead of duplicating it')
    path=registry.claim(key,identity,suggested)
    actual_cfg,actual_job=cfg,job
    if (path/'manifest.json').exists():
        original=json.loads((path/'manifest.json').read_text());actual_cfg=original['config'];actual_job=original['job']
    used=run_job(actual_cfg,actual_job,dm,data,path,device,resume=resume or bool(previous),budget=budget)
    registry.record(path);return path,used

def endpoint(path,data,dm,device,dest,allow_partial=False,registry=None):
    m=json.loads((path/'manifest.json').read_text())
    identity=dict(checkpoint_fingerprint=m['fingerprint'],model_sha256=m['final_model_sha256'],step=m['finished_step'],
        val_sha256=dm['artifacts_sha256']['val.bin'],evaluation_source_sha256=sha(__file__),hardware=hardware(device))
    if dest.exists():
        result=json.loads(dest.read_text());assert result['identity']==identity,'Endpoint identity changed'
        return result
    measurement_identity=dict(model=m['final_model_sha256'],val=dm['artifacts_sha256']['val.bin'],
        evaluator=sha(ROOT/'src/language_model.py'),hardware=hardware(device),
        context=m['config']['model']['context'],batch=m['config']['microbatch'])
    measurement_signature=hashlib.sha256(json.dumps(measurement_identity,sort_keys=True).encode()).hexdigest()
    cached=registry.measurement(measurement_signature) if registry else None
    if cached:
        result=dict(cached[0],identity=identity,reused_measurement_from=cached[1]);json_write(dest,result);return result
    if (path/'FAILED').exists():
        result=dict(identity=identity,status='failed',reason=m['failure_reason'],full_val_ce=None,
                    full_val_perplexity=None,evaluated_targets=0)
    else:
        assert (path/'COMPLETE').exists() or allow_partial and m['status'] in ['partial','complete']
        c=torch.load(path/'checkpoint.pt',map_location='cpu',weights_only=True)
        assert c['fingerprint']==m['fingerprint'] and c['step']==m['finished_step']
        model=CausalLM(vocab_size=dm['vocab_size'],**m['config']['model']).to(device)
        model.load_state_dict(c['model']);assert state_hash(model)==m['final_model_sha256']
        tokens=np.memmap(data/'val.bin',dtype=np.uint16,mode='r');context=m['config']['model']['context']
        v=evaluate(model,tokens,context,m['config']['microbatch'],(len(tokens)-1)//context,device)
        finite=math.isfinite(v['val_loss'])
        result=dict(identity=identity,status='complete' if finite else 'evaluation_failed',
            reason=None if finite else 'Nonfinite full-validation CE',
            full_val_ce=v['val_loss'] if finite else None,full_val_perplexity=v['perplexity'] if finite else None,
            token_accuracy=v['token_accuracy'],evaluated_targets=v['val_tokens'])
        del c,model,tokens
    json_write(dest,result)
    if registry and result['status']=='complete':registry.save_measurement(measurement_signature,result,dest)
    gc.collect()
    if device=='mps':torch.mps.empty_cache()
    return result
