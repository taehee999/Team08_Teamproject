#!/usr/bin/env python3
"""Fast mechanistic tests: curved valley and a shifted valley, official optimizers."""
import copy,csv,hashlib,html,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.vendor.ademamix.ademamix import AdEMAMix
from scripts.run_language import json_write

OUT=ROOT/'results/ademamix_toy_01';FIG=ROOT/'output/ademamix_toy'
METHODS={'adamw_short':(.9,None),'adamw_long':(.999,None),'mix_1000':(.9,.999),'mix_10000':(.9,.9999)}
COLORS=['#167d8d','#df8c24','#7255ac','#b8495b']
CFG=dict(steps=3000,shift_step=1500,seeds=[60,61,62,63,64],noise_sd=.1,init_jitter=.02,
    learning_rates=[.001,.003,.01,.03],clip_norm=10.,alpha=8.,mix_warmup=300,
    dtype='float64',device='cpu',function='Rosenbrock',start=[-3.,5.],shift=[-2.,1.],
    selection='Lowest final clean objective in deterministic zero-noise search per method',
    note='Mechanistic illustration, not a language-model benchmark; LR is tuned on stationary objective only')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def objective(p,shift=(0.,0.)):
    x,y=p.detach().numpy()-np.asarray(shift);return float((1-x)**2+100*(y-x*x)**2)
def gradient(p,shift):
    x,y=p.detach().numpy()-np.asarray(shift);return np.array([2*(x-1)-400*x*(y-x*x),200*(y-x*x)])
def make(method,lr,start):
    p=torch.nn.Parameter(torch.tensor(start,dtype=torch.float64));b,b3=METHODS[method]
    opt=(torch.optim.AdamW([p],lr=lr,betas=(b,.999),weight_decay=0.,foreach=False)
         if b3 is None else AdEMAMix([p],lr=lr,betas=(b,.999,b3),alpha=8.,
             beta3_warmup=300,alpha_warmup=300,weight_decay=0.))
    return p,opt
def execute(method,lr,seed,phase,parent=None,reset=False):
    ident=f'{phase}_{method}_lr{lr:g}_s{seed}'+('_reset_slow' if reset else '')
    folder=OUT/'runs'/ident
    if (folder/'COMPLETE').exists():return json.loads((folder/'summary.json').read_text())
    if folder.exists():raise RuntimeError('Partial toy result retained; inspect rather than silently replaying '+ident)
    folder.mkdir(parents=True)
    start=np.array(CFG['start'],float)+(np.random.default_rng(seed).normal(0,.02,2) if phase!='tune' else 0)
    p,opt=make(method,lr,start);first=0;shift=(0.,0.);noise=0. if phase=='tune' else .1
    if parent:
        state=torch.load(parent,map_location='cpu',weights_only=True)
        with torch.no_grad():p.copy_(state['p'])
        opt.load_state_dict(state['optimizer']);first=1500;shift=CFG['shift']
        if reset:opt.state[p]['exp_avg_slow'].zero_()
    rows=[];failed=None
    for step in range(first,3001):
        if step%25==0:rows.append(dict(step=step,objective=objective(p,shift),x=p[0].item(),y=p[1].item()))
        if step==1500 and phase=='stationary':
            torch.save(dict(p=p.detach().clone(),optimizer=copy.deepcopy(opt.state_dict()),step=step),folder/'branch_parent.pt')
        if step==3000:break
        g=gradient(p,shift)
        if noise:g+=np.random.default_rng(np.random.SeedSequence([seed,step+1,20261120])).normal(0,noise,2)
        norm=np.linalg.norm(g);g*=min(1.,10./max(norm,1e-30))
        p.grad=torch.from_numpy(g);opt.step()
        if not torch.isfinite(p).all():failed='nonfinite parameters';break
    torch.save(dict(p=p.detach(),optimizer=opt.state_dict(),step=step),folder/'checkpoint.pt')
    with (folder/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    final=objective(p,shift) if torch.isfinite(p).all() else None
    summary=dict(id=ident,method=method,lr=lr,seed=seed,phase=phase,reset_slow=reset,
        final_objective=final,mean_log1p_objective=float(np.mean([np.log1p(r['objective']) for r in rows])),
        first_target_step=next((r['step'] for r in rows if r['objective']<.1),None),
        status='failed' if failed else 'complete',source=str(folder),parent=str(parent) if parent else None)
    json_write(folder/'summary.json',summary);(folder/('FAILED' if failed else 'COMPLETE')).write_text(failed or 'done\n')
    print(ident,'final objective',final,flush=True);return summary
def main():
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
    identity=dict(config=CFG,controller_sha256=sha(__file__),official_optimizer_sha256=sha(ROOT/'src/vendor/ademamix/ademamix.py'))
    if (OUT/'plan.json').exists():assert json.loads((OUT/'plan.json').read_text())==identity
    else:json_write(OUT/'plan.json',identity);(OUT/'controller.py').write_text(Path(__file__).read_text())
    tuning=[execute(m,lr,0,'tune') for m in METHODS for lr in CFG['learning_rates']]
    selection={m:min([r for r in tuning if r['method']==m and r['status']=='complete'],key=lambda r:(r['final_objective'],r['lr']))['lr'] for m in METHODS}
    json_write(OUT/'selection.json',selection);records=list(tuning)
    for seed in CFG['seeds']:
        for m in METHODS:
            base=execute(m,selection[m],seed,'stationary');records.append(base)
            parent=Path(base['source'])/'branch_parent.pt'
            records.append(execute(m,selection[m],seed,'shift',parent))
            if m.startswith('mix'):records.append(execute(m,selection[m],seed,'shift',parent,True))
        json_write(OUT/'records.json',records)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    def curves(row):
        with (Path(row['source'])/'metrics.csv').open() as f:return [{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]
    fig,axs=plt.subplots(1,2,figsize=(11,4.3))
    for m,c in zip(METHODS,COLORS):
        for ax,phase in zip(axs,['stationary','shift']):
            rr=[r for r in records if r['phase']==phase and r['method']==m and not r['reset_slow']]
            cc=[curves(r) for r in rr];x=[r['step'] for r in cc[0]];y=np.array([[r['objective'] for r in z] for z in cc])
            ax.plot(x,y.mean(0),label=m,color=c);ax.fill_between(x,np.maximum(1e-8,y.mean(0)-y.std(0,ddof=1)),y.mean(0)+y.std(0,ddof=1),color=c,alpha=.13)
            ax.set(yscale='log',xlabel='Global updates',ylabel='True objective (lower is better)',title=phase);ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(FIG/('01_stationary_and_shift.'+ext),dpi=180)
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4.3))
    effects=[]
    for ax,m in zip(axs,['mix_1000','mix_10000']):
        for reset,color in [(False,'#167d8d'),(True,'#b8495b')]:
            cc=[curves(r) for r in records if r['phase']=='shift' and r['method']==m and r['reset_slow']==reset]
            ax.plot([r['step']-1500 for r in cc[0]],np.mean([[r['objective'] for r in z] for z in cc],axis=0),label='clear slow only' if reset else 'keep all moments',color=color)
        d=[]
        for seed in CFG['seeds']:
            rr=[r for r in records if r['phase']=='shift' and r['method']==m and r['seed']==seed]
            keep=next(r for r in rr if not r['reset_slow']);reset=next(r for r in rr if r['reset_slow'])
            d.append(reset['mean_log1p_objective']-keep['mean_log1p_objective'])
        effects.append(dict(method=m,metric='mean log1p objective over post-shift interval',reset_minus_keep_mean=float(np.mean(d)),seed_differences=d))
        ax.set(yscale='log',xlabel='Updates after objective shift',ylabel='Mean true objective',title=m);ax.legend(fontsize=9)
    fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(FIG/('02_clear_slow_memory.'+ext),dpi=180)
    plt.close(fig)
    groups=[]
    for phase in ['stationary','shift']:
        for m in METHODS:
            for reset in ([False,True] if phase=='shift' and m.startswith('mix') else [False]):
                rr=[r for r in records if r['phase']==phase and r['method']==m and r['reset_slow']==reset];v=[r['final_objective'] for r in rr]
                groups.append(dict(phase=phase,method=m,reset_slow=reset,n=len(rr),mean=float(np.mean(v)),sd=float(np.std(v,ddof=1)),lr=selection[m]))
    result=dict(selection=selection,groups=groups,reset_effects=effects,record_count=len(records),notes=CFG['note'])
    json_write(FIG/'analysis.json',result)
    table=''.join(f'<tr><td>{g["phase"]}</td><td>{g["method"]}</td><td>{g["reset_slow"]}</td><td>{g["lr"]}</td><td>{g["mean"]:.5g} ± {g["sd"]:.3g}</td></tr>' for g in groups)
    (FIG/'index.html').write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AdEMAMix 빠른 기전 실험</title><style>body{max-width:1050px;margin:40px auto;padding:20px;font:16px/1.7 sans-serif;color:#183e38}img{width:100%}td,th{padding:10px;border-bottom:1px solid #ddd}table{width:100%}</style><h1>AdEMAMix · 곡선 골짜기와 환경 변화</h1><p>공식 optimizer를 사용한 2차원 Rosenbrock 함수 실험입니다. 학습률은 방법별로 결정론적 탐색에서 고르고, 이후 초기값·gradient noise가 다른 5개 seed에서 비교했습니다. 언어모델 성능을 대신하는 결과가 아닙니다.</p><img src="01_stationary_and_shift.png"><p>환경 변화는 1,500회에서 골짜기를 이동했습니다. 아래 초기화는 slow EMA만 0으로 만들며 fast EMA·제곱 평균·step·학습률은 보존합니다.</p><img src="02_clear_slow_memory.png"><table><tr><th>과제</th><th>방법</th><th>slow만 초기화</th><th>LR</th><th>최종 목적함수 평균 ± SD</th></tr>'+table+'</table><p><a href="analysis.json">요약 JSON</a> · <a href="../../results/ademamix_toy_01/records.json">모든 관측 경로</a></p></html>')
    (OUT/'COMPLETE').write_text('All toy conditions saved; no LM claims.\n');print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
