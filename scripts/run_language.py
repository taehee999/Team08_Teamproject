#!/usr/bin/env python3
"""Resumable, paired language-model optimization comparisons on fixed tokens."""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import numpy as np
import torch
from torch.nn import functional as F
from src.language_model import CausalLM,sample_batch,make_optimizer,scheduled_lr,evaluate,sync


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_write(path,value):
    temp=Path(str(path)+'.tmp');temp.write_text(json.dumps(value,indent=2,allow_nan=False));temp.replace(path)


def csv_write(path,rows):
    if not rows:return
    temp=Path(str(path)+'.tmp')
    with temp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    temp.replace(path)


def hardware(device):
    gpu=torch.cuda.get_device_name() if device=='cuda' else platform.processor() or platform.machine()
    if device=='mps':gpu=subprocess.check_output(['/usr/sbin/sysctl','-n','machdep.cpu.brand_string'],text=True).strip()
    return dict(backend=device,torch=str(torch.__version__),machine=platform.machine(),gpu=gpu)


def source_hashes():
    files=['src/language_model.py','scripts/run_language.py','src/vendor/ademamix/ademamix.py']
    return {name:sha(ROOT/name) for name in files}


def jobs(cfg):
    return [dict(method=method,seed=seed,lr=lr) for seed in cfg['seeds'] for method in cfg['methods'] for lr in cfg['learning_rates']]


def job_id(job):return f"{job['method']['name']}_lr{job['lr']:g}_s{job['seed']}"


def new_window():return dict(loss_sum=0.,grad_sum=0.,grad_max=0.,clipped=0,n=0)


def state_hash(model):
    h=hashlib.sha256()
    for name,p in model.state_dict().items():h.update(name.encode());h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def run_job(cfg,job,data_manifest,data_dir,out,device,resume=False,budget=None,allow_hardware_change=False):
    out=Path(out);current_hw=hardware(device)
    fingerprint=hashlib.sha256(json.dumps(dict(config=cfg,job=job,data=data_manifest['artifacts_sha256'],source=source_hashes()),sort_keys=True).encode()).hexdigest()
    if (out/'COMPLETE').exists() or (out/'FAILED').exists():
        m=json.loads((out/'manifest.json').read_text())
        if m['fingerprint']!=fingerprint:raise ValueError('Completed run identity differs')
        return 0
    if out.exists() and not resume:raise FileExistsError('Existing run: use --resume to continue its saved state')
    out.mkdir(parents=True,exist_ok=True)
    tokens={name:np.memmap(data_dir/(name+'.bin'),dtype=np.uint16,mode='r') for name in ['train','val']}
    torch.manual_seed(job['seed'])
    model=CausalLM(vocab_size=data_manifest['vocab_size'],**cfg['model']).to(device)
    opt=make_optimizer(model,job['method'],job['lr'],cfg['weight_decay'],cfg['steps'])
    step=0;rows=[];elapsed=0.;window=new_window();initial_hash=state_hash(model);segments=[];failure=None
    if (out/'checkpoint.pt').exists():
        checkpoint=torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=True)
        if checkpoint['fingerprint']!=fingerprint:raise ValueError('Config, data or training source changed; start a separate output')
        if checkpoint['hardware']!=current_hw and not allow_hardware_change:raise ValueError('Hardware/version changed; --allow-hardware-change records mixed timing explicitly')
        model.load_state_dict(checkpoint['model']);opt.load_state_dict(checkpoint['optimizer'])
        step=checkpoint['step'];rows=checkpoint['rows'];elapsed=checkpoint['train_seconds'];window=checkpoint['window']
        initial_hash=checkpoint['initial_model_sha256'];segments=checkpoint['segments']
    segments.append(dict(start_step=step,started_utc=datetime.now(timezone.utc).isoformat(),hardware=current_hw))
    manifest=dict(fingerprint=fingerprint,config=cfg,job=job,data_identity=data_manifest,hardware=current_hw,
                  parameters=sum(p.numel() for p in model.parameters()),initial_model_sha256=initial_hash,
                  source_sha256=source_hashes(),segments=segments,official_test_evaluated=False,
                  purpose=cfg['purpose'],precision='float32',dropout=0.)
    manifest['determinism']=dict(requested=True,warn_only=device=='mps',
        limitation='MPS embedding backward is not deterministic; seeds, initialization and token sampling are controlled, but bitwise GPU replay is not promised.' if device=='mps' else 'Deterministic algorithms required on this backend.')
    json_write(out/'manifest.json',manifest)
    for name in source_hashes():
        dst=out/'source'/name;dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():shutil.copyfile(ROOT/name,dst)

    def save():
        # One atomic checkpoint owns metrics and progress; CSV is a derived view.
        checkpoint=dict(fingerprint=fingerprint,model=model.state_dict(),optimizer=opt.state_dict(),
                        step=step,rows=rows,train_seconds=elapsed,window=window,hardware=current_hw,
                        initial_model_sha256=initial_hash,segments=segments)
        temp=out/'checkpoint.tmp';torch.save(checkpoint,temp);temp.replace(out/'checkpoint.pt')
        csv_write(out/'metrics.csv',rows)

    def observe():
        nonlocal window
        metrics=evaluate(model,tokens['val'],cfg['model']['context'],cfg['microbatch'],cfg['eval_blocks'],device)
        record=dict(step=step,tokens_seen=step*cfg['microbatch']*cfg['accumulation']*cfg['model']['context'],
                    train_seconds=elapsed,learning_rate=opt.param_groups[0]['lr'],
                    train_batch_loss=window['loss_sum']/window['n'] if window['n'] else None,
                    mean_grad_norm=window['grad_sum']/window['n'] if window['n'] else None,
                    max_grad_norm=window['grad_max'] if window['n'] else None,
                    clipped_fraction=window['clipped']/window['n'] if window['n'] else None,**metrics)
        if not math.isfinite(record['val_loss']):raise FloatingPointError('Nonfinite validation loss')
        rows.append(record);window=new_window();save()
        print(f"{out.name} step {step}/{cfg['steps']} | val CE {metrics['val_loss']:.4f} | train {elapsed:.1f}s",flush=True)

    if not rows:observe()
    start_step=step
    while step<cfg['steps'] and (budget is None or step-start_step<budget):
        model.train();sync(device);tick=time.perf_counter();opt.zero_grad(set_to_none=True)
        next_step=step+1
        lr=scheduled_lr(next_step,cfg['steps'],job['lr'],cfg['warmup_steps'],cfg['lr_floor_ratio'])
        for group in opt.param_groups:group['lr']=lr
        batch_loss=0.
        try:
            for micro in range(cfg['accumulation']):
                x,y=sample_batch(tokens['train'],job['seed'],next_step,micro,cfg['microbatch'],cfg['model']['context'],device)
                logits=model(x);loss=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1))
                if not torch.isfinite(loss).item():raise FloatingPointError('Nonfinite training loss')
                (loss/cfg['accumulation']).backward();batch_loss+=loss.detach().item()/cfg['accumulation']
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['clip_norm'],foreach=False).item()
            if not math.isfinite(norm):raise FloatingPointError('Nonfinite gradient norm')
            opt.step();sync(device);elapsed+=time.perf_counter()-tick;step=next_step
            window['loss_sum']+=batch_loss;window['grad_sum']+=norm;window['grad_max']=max(window['grad_max'],norm)
            window['clipped']+=int(norm>cfg['clip_norm']);window['n']+=1
            if step%cfg['eval_every']==0 or step==cfg['steps']:observe()
            elif step%cfg['checkpoint_every']==0:save()
        except FloatingPointError as error:
            failure=str(error);break
    save()
    manifest.update(finished_step=step,status='failed' if failure else 'complete' if step==cfg['steps'] else 'partial',
                    failure_reason=failure,train_seconds=elapsed,segments=segments,final_model_sha256=state_hash(model),
                    mixed_hardware=len({json.dumps(s['hardware'],sort_keys=True) for s in segments})>1)
    json_write(out/'manifest.json',manifest)
    if failure:(out/'FAILED').write_text(failure+'\n')
    elif step==cfg['steps']:(out/'COMPLETE').write_text('Fixed training budget completed\n')
    return step-start_step


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out',required=True)
    p.add_argument('--data',default=str(ROOT/'data/language_rpv2_8k'));p.add_argument('--device',choices=['auto','cpu','mps','cuda'],default='auto')
    p.add_argument('--resume',action='store_true');p.add_argument('--max-new-steps',type=int);p.add_argument('--job',type=int)
    p.add_argument('--list-jobs',action='store_true');p.add_argument('--allow-hardware-change',action='store_true')
    a=p.parse_args();cfg=json.loads(Path(a.config).read_text());planned=jobs(cfg)
    if a.list_jobs:
        print(json.dumps([dict(index=i,id=job_id(j),steps=cfg['steps'],tokens=cfg['steps']*cfg['microbatch']*cfg['accumulation']*cfg['model']['context']) for i,j in enumerate(planned)],indent=2));return
    if a.max_new_steps is not None and a.max_new_steps<1:raise ValueError('Positive step budget required')
    if a.job is not None:planned=[planned[a.job]]
    device=('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu') if a.device=='auto' else a.device
    if device=='mps' and not torch.backends.mps.is_available():raise RuntimeError('MPS GPU unavailable')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True,warn_only=device=='mps');torch.backends.cudnn.benchmark=False
    if torch.cuda.is_available():torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    data=Path(a.data).resolve();out=Path(a.out).resolve()
    if not (data/'COMPLETE').exists():raise ValueError('Prepare the token corpus first')
    dm=json.loads((data/'manifest.json').read_text())
    for name,digest in dm['artifacts_sha256'].items():
        if sha(data/name)!=digest:raise ValueError('Corpus file changed: '+name)
    out.mkdir(parents=True,exist_ok=True)
    config_path=out/'suite_config.json'
    if config_path.exists() and json.loads(config_path.read_text())!=cfg:raise ValueError('Suite config changed')
    json_write(config_path,cfg)
    budget=a.max_new_steps
    for job in planned:
        if budget is not None and budget<=0:break
        used=run_job(cfg,job,dm,data,out/job_id(job),device,a.resume,budget,a.allow_hardware_change)
        if budget is not None:budget-=used
    all_ids=[job_id(j) for j in jobs(cfg)]
    if all((out/ident/'COMPLETE').exists() or (out/ident/'FAILED').exists() for ident in all_ids):
        (out/'COMPLETE').write_text('All planned jobs terminated; inspect failures\n')


if __name__=='__main__':main()
