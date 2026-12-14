"""Optional PyTorch CNN and HF Fashion-MNIST adapter. No remote Python is executed."""
import csv,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from src.experiment import first_sustained,tail_wobble

class EMASGD(torch.optim.Optimizer):
    def __init__(self,params,lr=.1,beta=.9,mode='ema_bc'):
        if not 0<=beta<1 or lr<=0 or mode not in ('ema_bc','ema_raw','sum','sum_scaled'):
            raise ValueError('Invalid optimizer settings')
        super().__init__(params,dict(lr=lr,beta=beta,mode=mode))

    @torch.no_grad()
    def step(self,closure=None):
        loss=None
        if closure:
            with torch.enable_grad():loss=closure()
        self.last_grad_norm=0.;self.last_update_norm=0.;self.last_alignment=None
        stats=[]
        for group in self.param_groups:
            b,mode,lr=group['beta'],group['mode'],group['lr']
            for p in group['params']:
                if p.grad is None:continue
                if p.grad.is_sparse:raise RuntimeError('Sparse gradients are unsupported')
                s=self.state[p]
                if not s:s.update(t=0,m=torch.zeros_like(p))
                s['t']+=1;s['m'].mul_(b).add_(p.grad,alpha=1 if mode.startswith('sum') else 1-b)
                d=s['m']/(1-b**s['t']) if mode=='ema_bc' else (1-b)*s['m'] if mode=='sum_scaled' else s['m']
                stats.append(torch.stack([p.grad.square().sum(),d.square().sum(),(p.grad*d).sum()]))
                p.add_(d,alpha=-lr)
        if stats:
            g2,d2,dot=torch.stack(stats).sum(0).tolist()
            self.last_grad_norm=g2**.5;self.last_update_norm=d2**.5*self.param_groups[0]['lr']
            if g2*d2>0:self.last_alignment=dot/(g2*d2)**.5
        return loss

def model_factory():
    return nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                         nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                         nn.Flatten(),nn.Linear(32*7*7,64),nn.ReLU(),nn.Linear(64,10))

def load_fashion(revision,train_limit=None,val_limit=None):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    repo='zalando-datasets/fashion_mnist'
    sha=HfApi().dataset_info(repo,revision=revision).sha
    ds=load_dataset(repo,revision=sha)
    y=np.array(ds['train']['label']);ids=np.arange(len(y))
    train,val=train_test_split(ids,test_size=10000,random_state=2026,stratify=y)
    if train_limit and train_limit<len(train):
        train,_=train_test_split(train,train_size=train_limit,stratify=y[train],random_state=2026)
    if val_limit and val_limit<len(val):
        val,_=train_test_split(val,train_size=val_limit,stratify=y[val],random_state=2026)
    x=np.stack([np.asarray(im,dtype=np.uint8) for im in ds['train']['image']])
    xt=np.stack([np.asarray(im,dtype=np.uint8) for im in ds['test']['image']])
    yt=np.array(ds['test']['label'])
    # Unique combined IDs make train/val/test disjointness auditable.
    split={'train':train,'val':val,'test':np.arange(len(yt))+len(y)}
    data={k:(torch.from_numpy(x[v]).unsqueeze(1),torch.from_numpy(y[v])) for k,v in [('train',train),('val',val)]}
    data['test']=(torch.from_numpy(xt).unsqueeze(1),torch.from_numpy(yt))
    identity=dict(dataset=repo,revision=sha,train_limit=train_limit,val_limit=val_limit,
                  split_hash=hashlib.sha256(json.dumps({k:v.tolist() for k,v in split.items()},sort_keys=True).encode()).hexdigest())
    return data,split,identity

class TorchRunner:
    def __init__(self,data,device):self.data,self.device=data,torch.device(device)

    def sync(self):
        if self.device.type=='cuda':torch.cuda.synchronize()
        elif self.device.type=='mps':torch.mps.synchronize()

    @torch.no_grad()
    def evaluate(self,model,split):
        model.eval();x,y=self.data[split];loss=correct=0
        for start in range(0,len(y),512):
            xb=x[start:start+512].to(self.device,dtype=torch.float32)/255.
            yb=y[start:start+512].to(self.device)
            pred=model(xb);loss+=nn.functional.cross_entropy(pred,yb,reduction='sum').item()
            correct+=(pred.argmax(1)==yb).sum().item()
        return loss/len(y),correct/len(y)

    def __call__(self,task,beta,lr,seed,mode,spec,out,evaluate_test=False):
        if task!='fashion_mnist':raise ValueError('Torch runner expects fashion_mnist')
        torch.manual_seed(seed)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
        model=model_factory().to(self.device)
        opt=EMASGD(model.parameters(),lr,beta,mode)
        x,y=self.data['train']
        batches=np.random.default_rng(seed+10000).integers(0,len(y),(spec['steps'],spec['batch_size']))
        rows=[];elapsed=0.;reason='';start_time=time.perf_counter()
        for t in range(spec['steps']+1):
            if t%spec['eval_every']==0 or t==spec['steps']:
                loss,accuracy=self.evaluate(model,'val')
                # A separate fixed training probe is intentionally omitted; no noisy minibatch loss is substituted.
                rows.append(dict(step=t,loss=loss,accuracy=accuracy,train_loss=None,train_seconds=elapsed,
                                 update_norm=0. if t==0 else opt.last_update_norm,
                                 grad_norm=0. if t==0 else opt.last_grad_norm,
                                 alignment=None if t==0 else opt.last_alignment,x0=None,x1=None))
                if not np.isfinite(loss) or loss>1e6:
                    reason='nonfinite_or_loss_above_1e6';break
            if t==spec['steps']:break
            model.train();self.sync();tick=time.perf_counter()
            idx=batches[t];xb=x[idx].to(self.device,dtype=torch.float32)/255.;yb=y[idx].to(self.device)
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(model(xb),yb);loss.backward();opt.step()
            self.sync();elapsed+=time.perf_counter()-tick
            if not np.isfinite(opt.last_update_norm):reason='nonfinite_update';break
        success=not reason and rows[-1]['step']==spec['steps']
        hit,hit_sec=first_sustained(rows,spec['threshold'],spec['patience'])
        ident=f'{task}_{mode}_b{beta:g}_lr{lr:g}_s{seed}'
        with (out/'runs'/(ident+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        test_loss=test_acc=None
        if success:
            torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'seed':seed},out/'checkpoints'/(ident+'.pt'))
            if evaluate_test:test_loss,test_acc=self.evaluate(model,'test')
        return dict(run_id=ident,task=task,mode=mode,beta=beta,memory=1/(1-beta),lr=lr,seed=seed,
                    steps=spec['steps'],observed_step=rows[-1]['step'],status='ok' if success else 'diverged',
                    failure_reason=reason,final_loss=rows[-1]['loss'] if success else None,
                    final_accuracy=rows[-1]['accuracy'] if success else None,target_step=hit,
                    target_train_seconds=hit_sec,recovery_step=None,
                    tail_log_residual_sd=tail_wobble(rows) if success else None,
                    train_seconds=elapsed,wall_seconds=time.perf_counter()-start_time,
                    test_loss=test_loss,test_accuracy=test_acc)
