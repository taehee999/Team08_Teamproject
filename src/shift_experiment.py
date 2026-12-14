"""Paired momentum reset intervention on frozen Fashion-MNIST checkpoints.

The same weights, learning rate and future minibatches are used in each pair.
Both validation domains are evaluated throughout; official test is not loaded.
"""
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from src.torch_backend import EMASGD, model_factory


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_hash(state):
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def reset_momentum(optimizer):
    # Clear BOTH m and its age. Keeping the old t would suppress the first updates.
    # Parameter groups, weights and learning rate remain unchanged.
    optimizer.state.clear()


def corrupt_images(images, angle, noise_sd, seed):
    """One fixed corruption per image, shared by all runs. uint8 in/out."""
    rng = np.random.default_rng(seed)
    src = images.numpy()[:, 0]
    dst = np.empty_like(src)
    for i, pixels in enumerate(src):
        rotated = np.asarray(Image.fromarray(pixels).rotate(
            angle, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=0
        ), dtype=np.float32) / 255.0
        noisy = rotated + rng.normal(0, noise_sd, rotated.shape)
        dst[i] = np.rint(np.clip(noisy, 0, 1) * 255).astype(np.uint8)
    return torch.from_numpy(dst[:, None])


def load_training_data(parent, hf_home, allow_download=False):
    """Use only official training images and the exact existing train/val indices."""
    from datasets import Dataset, load_dataset
    parent, hf_home = Path(parent), Path(hf_home)
    manifest = json.loads((parent / 'manifest.json').read_text())
    identity = manifest['data_identity']
    revision = identity['revision']
    cached = hf_home / 'datasets/zalando-datasets___fashion_mnist/fashion_mnist/0.0.0' / revision / 'fashion_mnist-train.arrow'
    if cached.exists():
        ds = Dataset.from_file(str(cached))
        provenance = {'kind': 'cached_arrow', 'sha256': sha256_file(cached)}
    elif allow_download:
        ds = load_dataset(identity['dataset'], revision=revision, split='train')
        provenance = {'kind': 'pinned_huggingface_revision', 'revision': revision}
    else:
        raise FileNotFoundError('Pinned training cache missing; use --allow-download to fetch it.')
    split = json.loads((parent / 'split_indices.json').read_text())
    digest = hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()
    if digest != identity['split_hash']:
        raise ValueError('Parent split hash mismatch')
    x = torch.from_numpy(np.stack([np.asarray(im, dtype=np.uint8) for im in ds['image']])[:, None])
    y = torch.tensor(ds['label'], dtype=torch.long)
    train_ids, val_ids = split['train'], split['val']
    if set(train_ids) & set(val_ids) or len(x) != 60000:
        raise ValueError('Unexpected training split')
    return {'train': (x[train_ids], y[train_ids]), 'val': (x[val_ids], y[val_ids])}, split, identity, provenance


def continuation_batches(seed, n, parent_steps, steps, batch_size):
    # Continue the exact RNG stream used in TorchRunner, without replaying updates.
    return np.random.default_rng(seed + 10000).integers(
        0, n, (parent_steps + steps, batch_size)
    )[parent_steps:]


def write_csv(path, rows):
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean_auc(rows, key, horizon):
    selected = [r for r in rows if r['post_step'] <= horizon]
    if not selected or selected[-1]['post_step'] != horizon:
        return None
    return float(np.trapezoid([r[key] for r in selected], [r['post_step'] for r in selected]) / horizon)


def recovery_step(rows, threshold, patience):
    if threshold is None:
        return None
    # Report the first observation in a block of consecutive successful evaluations.
    for i in range(len(rows) - patience + 1):
        if all(r['shift_accuracy'] >= threshold for r in rows[i:i + patience]):
            return rows[i]['post_step']
    return None


class ShiftRunner:
    def __init__(self, data, shifted, device):
        self.data, self.shifted, self.device = data, shifted, torch.device(device)

    def sync(self):
        if self.device.type == 'mps':
            torch.mps.synchronize()
        elif self.device.type == 'cuda':
            torch.cuda.synchronize()

    @torch.no_grad()
    def evaluate(self, model, shifted=False):
        model.eval()
        x, y = self.data['val']
        if shifted:
            x = self.shifted['val']
        loss, correct = 0.0, 0
        for start in range(0, len(y), 512):
            xb = x[start:start + 512].to(self.device, dtype=torch.float32) / 255.0
            yb = y[start:start + 512].to(self.device)
            pred = model(xb)
            loss += nn.functional.cross_entropy(pred, yb, reduction='sum').item()
            correct += (pred.argmax(1) == yb).sum().item()
        return loss / len(y), correct / len(y)

    def run(self, checkpoint, beta, seed, domain, arm, config, out, norm_targets=None):
        if domain not in ('shift', 'clean_control') or arm not in ('keep', 'reset', 'reset_matched'):
            raise ValueError('Invalid intervention')
        out = Path(out)
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        model = model_factory().to(self.device)
        model.load_state_dict(state['model'])
        if arm == 'reset_matched':
            from src.norm_control import NormReplayEMA
            if norm_targets is None or len(norm_targets) != config['post_steps']:
                raise ValueError('A complete reference norm schedule is required')
            opt = NormReplayEMA(model.parameters(), config['learning_rate'], beta, norm_targets)
        else:
            opt = EMASGD(model.parameters(), config['learning_rate'], beta, 'ema_bc')
        opt.load_state_dict(state['optimizer'])
        parent_lr = config.get('parent_learning_rate', config['learning_rate'])
        if state['seed'] != seed or any(
            g['beta'] != beta or g['lr'] != parent_lr or g['mode'] != 'ema_bc'
            for g in opt.param_groups
        ):
            raise ValueError('Parent optimizer/config mismatch')
        ages = {int(s['t']) for s in opt.state.values()}
        if ages != {config['parent_steps']}:
            raise ValueError(f'Unexpected parent momentum ages: {ages}')
        initial_hash = tensor_hash(model.state_dict())
        for group in opt.param_groups:
            group['lr'] = config['learning_rate']
        if arm in ('reset', 'reset_matched'):
            reset_momentum(opt)
        initial_age = config['parent_steps'] if arm == 'keep' else 0
        x, y = self.data['train']
        if domain == 'shift':
            x = self.shifted['train']
        batches = continuation_batches(seed, len(y), config['parent_steps'], config['post_steps'], config['batch_size'])
        batch_hash = hashlib.sha256(batches.tobytes()).hexdigest()
        evaluations, diagnostics, elapsed, reason = [], [], 0.0, ''
        wall_start = time.perf_counter()
        eval_steps = set(config['eval_steps'])
        for t in range(config['post_steps'] + 1):
            if t in eval_steps:
                clean_loss, clean_acc = self.evaluate(model, False)
                shift_loss, shift_acc = self.evaluate(model, True)
                evaluations.append(dict(
                    post_step=t, global_step=config['parent_steps'] + t,
                    clean_loss=clean_loss, clean_accuracy=clean_acc,
                    shift_loss=shift_loss, shift_accuracy=shift_acc,
                    active_loss=shift_loss if domain == 'shift' else clean_loss,
                    train_seconds=elapsed
                ))
                if not np.isfinite([clean_loss, shift_loss]).all() or max(clean_loss, shift_loss) > 1e6:
                    reason = 'nonfinite_or_loss_above_1e6'
                    break
            if t == config['post_steps']:
                break
            model.train()
            self.sync()
            tick = time.perf_counter()
            idx = batches[t]
            xb = x[idx].to(self.device, dtype=torch.float32) / 255.0
            yb = y[idx].to(self.device)
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
            self.sync()
            elapsed += time.perf_counter() - tick
            diagnostics.append(dict(post_step=t + 1, minibatch_loss=loss.item(),
                                    grad_norm=opt.last_grad_norm, update_norm=opt.last_update_norm,
                                    alignment=opt.last_alignment,
                                    raw_update_norm=getattr(opt, 'last_raw_update_norm', None),
                                    target_update_norm=getattr(opt, 'last_target_norm', None),
                                    actual_update_norm=getattr(opt, 'last_actual_update_norm', None),
                                    norm_scale=getattr(opt, 'last_scale', None)))
            if not np.isfinite(opt.last_update_norm):
                reason = 'nonfinite_update'
                break
        success = not reason and evaluations[-1]['post_step'] == config['post_steps']
        ident = config.get('run_id_override', f'{domain}_b{beta:g}_s{seed}_{arm}')
        write_csv(out / 'runs' / (ident + '.csv'), evaluations)
        write_csv(out / 'diagnostics' / (ident + '.csv'), diagnostics)
        baseline, final = evaluations[0], evaluations[-1]
        drop = baseline['clean_accuracy'] - baseline['shift_accuracy']
        threshold = (baseline['shift_accuracy'] + config['recovery_fraction'] * drop
                     if drop > 0 and domain == 'shift' else None)
        final_hash = None
        if success:
            final_hash = tensor_hash(model.state_dict())
            torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), seed=seed,
                            parent_sha256=sha256_file(checkpoint), domain=domain, arm=arm,
                            post_step=config['post_steps']), out / 'checkpoints' / (ident + '.pt'))
        return dict(
            run_id=ident, domain=domain, arm=arm, beta=beta, memory=1 / (1 - beta), seed=seed,
            lr=config['learning_rate'], status='ok' if success else 'diverged', failure_reason=reason,
            observed_step=final['post_step'], parent_sha256=sha256_file(checkpoint),
            initial_model_sha256=initial_hash, final_model_sha256=final_hash,
            batch_sha256=batch_hash, initial_optimizer_age=initial_age,
            final_optimizer_age=initial_age + len(diagnostics),
            initial_clean_accuracy=baseline['clean_accuracy'], initial_shift_accuracy=baseline['shift_accuracy'],
            immediate_accuracy_drop=drop,
            early_active_loss_auc=mean_auc(evaluations, 'active_loss', config['primary_auc_horizon']),
            full_active_loss_auc=mean_auc(evaluations, 'active_loss', config['post_steps']),
            final_clean_loss=final['clean_loss'] if success else None,
            final_shift_loss=final['shift_loss'] if success else None,
            final_clean_accuracy=final['clean_accuracy'] if success else None,
            final_shift_accuracy=final['shift_accuracy'] if success else None,
            clean_accuracy_change=final['clean_accuracy'] - baseline['clean_accuracy'] if success else None,
            recovery_threshold=threshold, recovery_step=recovery_step(evaluations, threshold, config['recovery_patience']),
            train_seconds=elapsed, wall_seconds=time.perf_counter() - wall_start,
            test_evaluated=False
        )
