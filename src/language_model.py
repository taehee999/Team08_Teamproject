"""Small causal Transformer for controlled first-moment memory experiments."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__();self.heads=heads
        self.norm1=nn.LayerNorm(width);self.norm2=nn.LayerNorm(width)
        self.qkv=nn.Linear(width,3*width);self.proj=nn.Linear(width,width)
        self.ff=nn.Sequential(nn.Linear(width,4*width),nn.GELU(approximate='tanh'),nn.Linear(4*width,width))

    def forward(self,x):
        b,t,c=x.shape;q,k,v=self.qkv(self.norm1(x)).chunk(3,dim=-1)
        q,k,v=[a.view(b,t,self.heads,c//self.heads).transpose(1,2) for a in (q,k,v)]
        a=F.scaled_dot_product_attention(q,k,v,dropout_p=0.,is_causal=True)
        x=x+self.proj(a.transpose(1,2).contiguous().view(b,t,c))
        return x+self.ff(self.norm2(x))


class CausalLM(nn.Module):
    def __init__(self,vocab_size=8192,width=128,layers=4,heads=4,context=128):
        super().__init__()
        if width%heads:raise ValueError('width must be divisible by heads')
        self.context=context
        self.token=nn.Embedding(vocab_size,width);self.position=nn.Embedding(context,width)
        self.blocks=nn.Sequential(*(Block(width,heads) for _ in range(layers)))
        self.norm=nn.LayerNorm(width)
        self.apply(self._init)
        for name,p in self.named_parameters():
            if name.endswith('proj.weight') or name.endswith('ff.2.weight'):
                nn.init.normal_(p,std=.02/math.sqrt(2*layers))

    @staticmethod
    def _init(module):
        if isinstance(module,(nn.Embedding,nn.Linear)):
            nn.init.normal_(module.weight,std=.02)
            if getattr(module,'bias',None) is not None:nn.init.zeros_(module.bias)

    def forward(self,ids):
        if ids.shape[1]>self.context:raise ValueError('Sequence exceeds positional context')
        x=self.token(ids)+self.position(torch.arange(ids.shape[1],device=ids.device))
        # Tied input/output weights; no pretrained model or dropout is used.
        return F.linear(self.norm(self.blocks(x)),self.token.weight)


def sample_batch(tokens,seed,step,microbatch,batch_size,context,device):
    rng=np.random.default_rng(np.random.SeedSequence([int(seed),int(step),int(microbatch),20261119]))
    starts=rng.integers(0,len(tokens)-context,size=batch_size)
    indices=starts[:,None]+np.arange(context+1)[None,:]
    chunk=torch.from_numpy(np.asarray(tokens[indices],dtype=np.int64)).to(device)
    return chunk[:,:-1],chunk[:,1:]


def make_optimizer(model,spec,lr,weight_decay,total_steps):
    # Matrix weights decay; normalization vectors and biases do not.
    groups=[dict(params=[p for p in model.parameters() if p.ndim>=2],weight_decay=weight_decay),
            dict(params=[p for p in model.parameters() if p.ndim<2],weight_decay=0.)]
    if spec['kind']=='adamw':
        return torch.optim.AdamW(groups,lr=lr,betas=(spec['beta1'],spec.get('beta2',.999)),eps=1e-8,foreach=False,fused=False)
    if spec['kind']=='ademamix':
        from src.vendor.ademamix.ademamix import AdEMAMix
        warmup=spec.get('mix_warmup_steps',total_steps)
        return AdEMAMix(groups,lr=lr,betas=(spec.get('beta1',.9),spec.get('beta2',.999),spec['beta3']),
                        alpha=spec.get('alpha',8.),beta3_warmup=warmup,alpha_warmup=warmup,eps=1e-8)
    raise ValueError('Unknown optimizer')


def scheduled_lr(step,total,peak,warmup,floor_ratio=.1):
    if step<=warmup:return peak*step/max(1,warmup)
    fraction=(step-warmup)/max(1,total-warmup)
    return peak*(floor_ratio+(1-floor_ratio)*.5*(1+math.cos(math.pi*min(fraction,1.))))


@torch.no_grad()
def evaluate(model,tokens,context,batch_size,blocks,device):
    model.eval();blocks=min(blocks,(len(tokens)-1)//context)
    if blocks<1:raise ValueError('Validation corpus too small')
    summed=correct=count=0
    for start in range(0,blocks,batch_size):
        n=min(batch_size,blocks-start)
        indices=(np.arange(start,start+n)*context)[:,None]+np.arange(context+1)[None,:]
        seq=torch.from_numpy(np.asarray(tokens[indices],dtype=np.int64)).to(device)
        logits=model(seq[:,:-1]);target=seq[:,1:]
        summed+=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),target.reshape(-1),reduction='sum').item()
        correct+=(logits.argmax(-1)==target).sum().item();count+=target.numel()
    loss=summed/count
    return dict(val_loss=loss,perplexity=math.exp(loss) if loss<700 else None,token_accuracy=correct/count,val_tokens=count)


def sync(device):
    if str(device).startswith('mps'):torch.mps.synchronize()
    elif str(device).startswith('cuda'):torch.cuda.synchronize()
