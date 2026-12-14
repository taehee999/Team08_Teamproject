#!/usr/bin/env python3
"""Equal-budget 5.29M tuning, followed by state-preserving 50k comparisons."""
import argparse,copy,fcntl,gc,json,math,os,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scripts.run_language import run_job,jobs,job_id,source_hashes,hardware,json_write
from scripts.run_language_lr import endpoint,choose_rates,sha
from scripts.continue_language import recipe as adamw_recipe,bootstrap,recover_metadata,snapshot,tree_sha,model_sha
from src.experiment_registry import Registry,scientific_identity

def continuation_recipe(parent,target):
    m=json.loads((parent/'manifest.json').read_text())
    if m['job']['method']['kind']=='adamw':return adamw_recipe(parent,target)
    c=torch.load(parent/'checkpoint.pt',map_location='cpu',weights_only=True)
    assert (parent/'COMPLETE').exists() and m['status']=='complete'
    assert c['fingerprint']==m['fingerprint'] and c['step']==m['finished_step']==m['config']['steps']<target
    spec=m['job']['method'];assert spec['kind']=='ademamix' and spec['mix_warmup_steps']==c['step']
    assert all(int(v['step'])==c['step'] for v in c['optimizer']['state'].values())
    assert all(torch.isfinite(v[n]).all() for v in c['optimizer']['state'].values() for n in ['exp_avg_fast','exp_avg_slow','exp_avg_sq'])
    assert all(g['beta3_warmup']==g['alpha_warmup']==c['step'] for g in c['optimizer']['param_groups'])
    assert model_sha(c['model'])==m['final_model_sha256']
    rates={float(g['lr']) for g in c['optimizer']['param_groups']};assert len(rates)==1;rate=rates.pop()
    assert math.isclose(rate,m['job']['lr']*m['config']['lr_floor_ratio'],rel_tol=1e-12)
    cfg=copy.deepcopy(m['config']);job=copy.deepcopy(m['job']);job['lr']=rate
    cfg.update(steps=target,warmup_steps=0,lr_floor_ratio=1.,methods=[job['method']],seeds=[job['seed']],learning_rates=[rate],
        purpose='Stage 9 continuation: preserve fast, slow and squared moments; hold terminal LR and mature mixture')
    cfg['continuation']=dict(policy='hold_terminal_lr',parent_step=c['step'],parent_checkpoint_sha256=sha(parent/'checkpoint.pt'),
        parent_fingerprint=m['fingerprint'],parent_model_sha256=m['final_model_sha256'],parent_optimizer_sha256=tree_sha(c['optimizer']),controller_sha256=sha(__file__))
    lineage=dict(parent_path=str(parent),parent_manifest_sha256=sha(parent/'manifest.json'),parent_config=m['config'],parent_job=m['job'],
        parent_step=c['step'],parent_train_seconds=c['train_seconds'],inherited_model_sha256=model_sha(c['model']),
        inherited_optimizer_sha256=tree_sha(c['optimizer']),parent_checkpoint_sha256=sha(parent/'checkpoint.pt'),initial_model_sha256=m['initial_model_sha256'])
    return cfg,job,lineage

def selected_methods(records,cfg):
    choices={};groups=[];excluded=[]
    for method in cfg['methods']:
        try:r=choose_rates(records,[method],cfg['learning_rates'],cfg['seeds'])
        except ValueError as e:excluded.append(dict(method=method['name'],reason=str(e)));continue
        choices.update(r['choices']);groups+=r['groups']
    return dict(rule='Lowest mean full-validation CE among all-three-seed finite candidates; ties use lower LR',choices=choices,groups=groups,excluded=excluded)
