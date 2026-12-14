"""Numerical checks for the official nonzero slow EMA and scheduled resume."""
import copy
import io
import unittest
import torch
from src.vendor.ademamix.ademamix import AdEMAMix

class AdEMAMixStudyTests(unittest.TestCase):
    def test_nonzero_slow_memory_matches_scalar_recurrence(self):
        parameter=torch.nn.Parameter(torch.tensor([.5],dtype=torch.float64))
        opt=AdEMAMix([parameter],lr=.01,betas=(.9,.99,.999),alpha=8.,weight_decay=.1)
        x=.5;fast=slow=square=0.
        for step,g in enumerate([.2,-.3,.4,.1,-.5,.8,-.2],1):
            fast=.9*fast+.1*g;slow=.999*slow+.001*g;square=.99*square+.01*g*g
            expected=(fast/(1-.9**step)+8*slow)/((square/(1-.99**step))**.5+1e-8)
            x-=.01*(expected+.1*x)
            parameter.grad=torch.tensor([g],dtype=torch.float64);opt.step()
            self.assertAlmostEqual(parameter.item(),x,places=14)
            state=opt.state[parameter]
            for name,value in [('exp_avg_fast',fast),('exp_avg_slow',slow),('exp_avg_sq',square)]:
                self.assertAlmostEqual(state[name].item(),value,places=14)

    def test_scheduled_resume_restores_all_three_buffers(self):
        def make():
            p=torch.nn.Parameter(torch.tensor([.5,-.4],dtype=torch.float64))
            o=AdEMAMix([p],lr=.001,betas=(.9,.999,.9999),alpha=8.,
                beta3_warmup=12,alpha_warmup=12,weight_decay=.1)
            return p,o
        a,oa=make();b,ob=make()
        gradients=[torch.tensor([i*.01-.1,.3-i*.02],dtype=torch.float64) for i in range(15)]
        for i,g in enumerate(gradients):
            a.grad=g.clone();oa.step()
            if i<6:b.grad=g.clone();ob.step()
        checkpoint=io.BytesIO();torch.save(dict(p=b.detach(),o=ob.state_dict()),checkpoint);checkpoint.seek(0)
        state=torch.load(checkpoint,weights_only=True);b,ob=make()
        with torch.no_grad():b.copy_(state['p'])
        ob.load_state_dict(state['o'])
        for g in gradients[6:]:b.grad=g.clone();ob.step()
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        for name in ['exp_avg_fast','exp_avg_slow','exp_avg_sq']:
            torch.testing.assert_close(oa.state[a][name],ob.state[b][name],rtol=0,atol=0)
        self.assertEqual(oa.state[a]['step'],ob.state[b]['step'])

if __name__=='__main__':unittest.main()
