"""Diagnostic intervention: reset EMA direction, replay KEEP's global step norms.

This uses a separately measured reference trajectory. It is not proposed as an
online optimizer. The reference is selected by beta/seed/LR, never by validation.
"""
import math
import torch
from src.torch_backend import EMASGD


class NormReplayEMA(EMASGD):
    def __init__(self, params, lr, beta, targets):
        super().__init__(params, lr, beta, 'ema_bc')
        self.targets = tuple(float(x) for x in targets)
        if any(not math.isfinite(x) or x < 0 for x in self.targets):
            raise ValueError('Norm targets must be finite and nonnegative')
        self.schedule_step = 0

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None or len(self.param_groups) != 1:
            raise ValueError('Diagnostic optimizer supports one group and no closure')
        if self.schedule_step >= len(self.targets):
            raise ValueError('Reference norm schedule exhausted')
        group = self.param_groups[0]
        beta, lr = group['beta'], group['lr']
        directions, stats = [], []
        for p in group['params']:
            if p.grad is None:
                continue
            state = self.state[p]
            if not state:
                state.update(t=0, m=torch.zeros_like(p))
            state['t'] += 1
            state['m'].mul_(beta).add_(p.grad, alpha=1-beta)
            direction = state['m']/(1-beta**state['t'])
            directions.append((p, direction, p.clone()))
            stats.append(torch.stack([p.grad.square().sum(), direction.square().sum(), (p.grad*direction).sum()]))
        if not stats:
            raise ValueError('No gradients')
        g2,d2,dot = torch.stack(stats).sum(0).tolist()
        raw = lr*d2**.5
        target = self.targets[self.schedule_step]
        if raw == 0 and target > 0:
            raise ValueError('Cannot match a positive norm with zero direction')
        scale = target/raw if raw else 0.
        for p,direction,before in directions:
            p.add_(direction, alpha=-lr*scale)
        actual = torch.stack([(p-before).square().sum() for p,_,before in directions]).sum().sqrt().item()
        self.last_grad_norm = g2**.5
        self.last_raw_update_norm = raw
        self.last_target_norm = target
        self.last_scale = scale
        self.last_update_norm = raw*scale
        self.last_actual_update_norm = actual
        self.last_alignment = dot/(g2*d2)**.5 if g2*d2 > 0 and target > 0 else None
        self.schedule_step += 1
