import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from src.language_model import CausalLM,make_optimizer,sample_batch
from src.vendor.ademamix.ademamix import AdEMAMix,linear_hl_warmup_scheduler
from run_language import run_job


class LanguageExperimentTests(unittest.TestCase):
    def test_causal_predictions_do_not_see_future_tokens(self):
        torch.manual_seed(1);model=CausalLM(vocab_size=32,width=16,layers=2,heads=2,context=8).eval()
        a=torch.randint(0,32,(2,8));b=a.clone();b[:,5:]=(b[:,5:]+1)%32
        torch.testing.assert_close(model(a)[:,:5],model(b)[:,:5],rtol=0,atol=0)

    def test_paired_sampling_does_not_depend_on_global_rng(self):
        tokens=np.arange(300,dtype=np.uint16)
        a=sample_batch(tokens,40,12,0,4,8,'cpu');torch.manual_seed(913)
        b=sample_batch(tokens,40,12,0,4,8,'cpu')
        self.assertTrue(torch.equal(a[0],b[0]));self.assertTrue(torch.equal(a[1],a[0]+1))

    def test_official_ademamix_alpha_zero_matches_adamw(self):
        a=torch.nn.Parameter(torch.tensor([.5,-.2],dtype=torch.float64));b=torch.nn.Parameter(a.detach().clone())
        opt_a=torch.optim.AdamW([a],lr=.01,betas=(.9,.999),weight_decay=.1,foreach=False)
        opt_b=AdEMAMix([b],lr=.01,betas=(.9,.999,.9999),alpha=0.,weight_decay=.1)
        for i in range(20):
            a.grad=torch.tensor([.1+i*.02,-.3+i*.01],dtype=torch.float64);b.grad=a.grad.clone()
            opt_a.step();opt_b.step()
        torch.testing.assert_close(a,b,atol=1e-14,rtol=1e-13)
        self.assertAlmostEqual(linear_hl_warmup_scheduler(100,.9999,.9,100),.9999)

    def test_checkpoint_resume_preserves_model_optimizer_and_sampling(self):
        torch.set_num_threads(1)
        cfg=dict(purpose='unit test',model=dict(width=16,layers=1,heads=2,context=8),steps=6,
                 microbatch=2,accumulation=2,weight_decay=.1,clip_norm=1.,warmup_steps=2,
                 lr_floor_ratio=.1,eval_every=2,checkpoint_every=2,eval_blocks=4)
        job=dict(method=dict(name='a',kind='adamw',beta1=.99,beta2=.999),seed=4,lr=.001)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);data=root/'data';data.mkdir()
            rng=np.random.default_rng(3)
            for name in ['train','val']:rng.integers(0,32,300,dtype=np.uint16).tofile(data/(name+'.bin'))
            dm=dict(vocab_size=32,artifacts_sha256={'test_identity':'fixed'})
            run_job(cfg,job,dm,data,root/'complete','cpu')
            run_job(cfg,job,dm,data,root/'resume','cpu',budget=3)
            run_job(cfg,job,dm,data,root/'resume','cpu',resume=True)
            a=torch.load(root/'complete/checkpoint.pt',weights_only=True);b=torch.load(root/'resume/checkpoint.pt',weights_only=True)
            self.assertEqual(a['step'],b['step'])
            for key in a['model']:torch.testing.assert_close(a['model'][key],b['model'][key],rtol=0,atol=0)
            for x,y in zip(a['rows'],b['rows']):
                self.assertEqual(x['val_loss'],y['val_loss']);self.assertEqual(x['train_batch_loss'],y['train_batch_loss'])
            self.assertEqual(a['initial_model_sha256'],b['initial_model_sha256'])
            changed=copy.deepcopy(cfg);changed['steps']=7
            with self.assertRaises(ValueError):run_job(changed,job,dm,data,root/'resume','cpu',resume=True)


if __name__=='__main__':unittest.main()
