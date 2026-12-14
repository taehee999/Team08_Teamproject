import copy,hashlib,json,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from scripts.run_language import run_job
from scripts.run_ademamix_medium import continuation_recipe
from scripts.continue_language import bootstrap,tree_sha
from src.language_model import CausalLM,make_optimizer,sample_batch

class MediumContinuationTests(unittest.TestCase):
    def test_all_three_moments_and_global_step_survive_extension(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);data=root/'data';data.mkdir();rng=np.random.default_rng(17)
            for n in ['train','val']:rng.integers(0,32,257,dtype=np.uint16).tofile(data/(n+'.bin'))
            dm=dict(vocab_size=32,token_counts=dict(train=257,val=257),artifacts_sha256={n+'.bin':hashlib.sha256((data/(n+'.bin')).read_bytes()).hexdigest() for n in ['train','val']})
            cfg=dict(purpose='unit test only',model=dict(width=16,layers=1,heads=2,context=8),steps=4,microbatch=2,accumulation=1,
                weight_decay=.1,clip_norm=1.,warmup_steps=1,lr_floor_ratio=.1,eval_every=2,checkpoint_every=2,eval_blocks=2)
            job=dict(method=dict(name='mix',kind='ademamix',beta1=.9,beta2=.999,beta3=.9999,alpha=8.,mix_warmup_steps=4),seed=4,lr=.001)
            parent=root/'parent';run_job(cfg,job,dm,data,parent,'cpu');digest=hashlib.sha256((parent/'checkpoint.pt').read_bytes()).hexdigest()
            c=torch.load(parent/'checkpoint.pt',weights_only=True);lc,lj,lineage=continuation_recipe(parent,10);child=root/'child';bootstrap(parent,child,lc,lj,dm)
            b=torch.load(child/'checkpoint.pt',weights_only=True)
            self.assertEqual(tree_sha(c['optimizer']),tree_sha(b['optimizer']));self.assertEqual(tree_sha(c['model']),tree_sha(b['model']))
            model=CausalLM(vocab_size=32,**cfg['model']);model.load_state_dict(c['model'])
            opt=make_optimizer(model,lj['method'],lj['lr'],.1,10);opt.load_state_dict(c['optimizer'])
            tokens=np.memmap(data/'train.bin',dtype=np.uint16,mode='r')
            for step in range(5,11):
                opt.zero_grad(set_to_none=True);x,y=sample_batch(tokens,4,step,0,2,8,'cpu')
                loss=torch.nn.functional.cross_entropy(model(x).reshape(-1,32),y.reshape(-1));loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=False);opt.step()
            self.assertEqual(run_job(lc,lj,dm,data,child,'cpu',resume=True,budget=3),3)
            self.assertEqual(run_job(lc,lj,dm,data,child,'cpu',resume=True),3)
            actual=torch.load(child/'checkpoint.pt',weights_only=True)
            self.assertEqual(tree_sha(model.state_dict()),tree_sha(actual['model']))
            self.assertEqual(tree_sha(opt.state_dict()),tree_sha(actual['optimizer']))
            self.assertTrue(all(g['alpha_warmup']==g['beta3_warmup']==4 for g in actual['optimizer']['param_groups']))
            self.assertEqual(run_job(lc,lj,dm,data,child,'cpu',resume=True),0)
            self.assertEqual(digest,hashlib.sha256((parent/'checkpoint.pt').read_bytes()).hexdigest())

if __name__=='__main__':unittest.main()
