"""One training recipe for every model in the SNR benchmark.

The recipe mirrors the project defaults in config.py (Adam with ReduceLROnPlateau,
focal + label-smoothed cross-entropy, EMA weights, shift/scale/noise
augmentation) so DualBranchRepVGG is trained as designed.  The controls share
it exactly; auxiliary branch losses only exist for the dual-branch model.
"""
import copy
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.metrics import f1_score


@dataclass
class Recipe:
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 3e-4
    min_lr: float = 1e-5
    epochs: int = 80
    patience: int = 15
    lr_patience: int = 3
    aux_cls_weight: float = 0.25
    focal_gamma: float = 1.5
    label_smoothing: float = 0.02
    ema_decay: float = 0.999
    input_noise_std: float = 0.02
    input_scale_jitter: float = 0.05
    input_time_shift: int = 32
    seed: int = 42
    precision: str = 'fp32'  # fp32 | bf16 | fp16


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Auto-tuned kernels keep the twelve runs short: seeded, but not bit-exact.
    torch.backends.cudnn.benchmark = True


def forward_model(model, x):
    """Return the fused logits and whatever auxiliary branch logits the model defines."""
    out = model(x)
    if not isinstance(out, dict):
        return out, []
    return out['logits'], [b for b in (out['low_logits'], out['high_logits']) if b is not None]


class ClassificationLoss(nn.Module):
    def __init__(self, counts, focal_gamma, label_smoothing):
        super().__init__()
        weights = counts.sum() / np.maximum(counts, 1)
        self.register_buffer('weights', torch.tensor(weights / weights.mean(), dtype=torch.float32))
        self.ce = nn.CrossEntropyLoss(weight=self.weights, reduction='none', label_smoothing=label_smoothing)
        self.gamma = focal_gamma

    def forward(self, logits, labels):
        loss = self.ce(logits, labels)
        if self.gamma:
            pt = logits.softmax(1).gather(1, labels[:, None]).squeeze(1)
            loss = (1 - pt).pow(self.gamma) * loss
        return loss.mean()


def augment(x, recipe):
    """Circular time shift, scale jitter and Gaussian noise on standardized waveforms."""
    if recipe.input_time_shift > 0:
        length = x.shape[1]
        shifts = torch.randint(-recipe.input_time_shift, recipe.input_time_shift + 1, (len(x),), device=x.device)
        indices = (torch.arange(length, device=x.device)[None, :] - shifts[:, None]) % length
        x = x.gather(1, indices)
    if recipe.input_scale_jitter > 0:
        x = x * (1 + recipe.input_scale_jitter * torch.randn(len(x), 1, device=x.device))
    if recipe.input_noise_std > 0:
        x = x + recipe.input_noise_std * torch.randn_like(x)
    return x


def ema_decay(decay, updates):
    """Decay after ``updates`` optimizer steps, ramping up as min(decay, (1+n)/(10+n)).

    Without the ramp a 0.999 average still holds 37% of the random initialisation
    after eleven epochs, which blinds the LR scheduler and early stopping.  The
    ramp is TensorFlow's convention: the initialisation is gone within ten steps
    and the configured decay is reached after about 9000 updates.
    """
    return min(decay, (1 + updates) / (10 + updates))


@torch.no_grad()
def ema_update(ema, model, decay, updates):
    decay = ema_decay(decay, updates)
    source = model.state_dict()
    for name, value in ema.state_dict().items():
        if value.is_floating_point() and 'running_' not in name:
            value.mul_(decay).add_(source[name], alpha=1 - decay)
        else:
            value.copy_(source[name])


@torch.no_grad()
def predict(model, x, batch_size=512):
    model.eval()
    predictions = []
    for start in range(0, len(x), batch_size):
        predictions.append(forward_model(model, x[start:start + batch_size])[0].argmax(1).cpu())
    return torch.cat(predictions).numpy()


def train_and_evaluate(model, splits, recipe, out_dir, info, log=print, device=None,
                       augment_fn=augment, normalization_source=None, record_val_loss=False):
    """Train on splits['train'], pick the epoch on splits['val'], report splits['test'].

    Waveforms are standardized with the training mean/std and the whole dataset
    stays on the device.
    """
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(recipe.seed)
    torch.backends.cudnn.benchmark = getattr(model, 'cudnn_benchmark', True)
    class_names = list(info['class_names'])
    n_classes = len(class_names)
    y = {split: y for split, (_, y) in splits.items()}
    train_x = splits['train'][0] if normalization_source is None else normalization_source
    mean, std = float(train_x.mean(dtype=np.float64)), float(train_x.std(dtype=np.float64))
    tensors = {split: torch.from_numpy(np.ascontiguousarray(x)).to(device) for split, (x, _) in splits.items()}
    for x in tensors.values():
        x.sub_(mean).div_(std)
    train_x, val_x, test_x = (tensors[split] for split in ('train', 'val', 'test'))
    labels = {split: torch.from_numpy(np.ascontiguousarray(y)).long().to(device) for split, y in y.items()}
    model = model.to(device)
    fit = getattr(model.frontend if getattr(model, 'frontend', None) is not None else model,
                  'fit_normalization', None)
    if fit is not None:
        fit(train_x)
    loss_fn = ClassificationLoss(np.bincount(y['train'], minlength=n_classes),
                                 recipe.focal_gamma, recipe.label_smoothing).to(device)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.Adam(model.parameters(), lr=recipe.lr, weight_decay=recipe.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode='max', factor=0.5, patience=recipe.lr_patience, min_lr=recipe.min_lr)
    autocast = {'bf16': torch.bfloat16, 'fp16': torch.float16}.get(recipe.precision)
    scaler = torch.amp.GradScaler(device, enabled=recipe.precision == 'fp16')

    best, bad, best_epoch, best_state, history, updates = -1.0, 0, 0, None, [], 0
    for epoch in range(1, recipe.epochs + 1):
        started = time.perf_counter()
        model.train()
        order = torch.randperm(len(train_x), device=device)
        loss_sum = torch.zeros((), device=device)
        correct = 0
        for start in range(0, len(order), recipe.batch_size):
            index = order[start:start + recipe.batch_size]
            x, target = augment_fn(train_x[index], recipe), labels['train'][index]
            with torch.autocast(device, dtype=autocast or torch.float16, enabled=autocast is not None):
                logits, aux = forward_model(model, x)
                loss = loss_fn(logits, target) + recipe.aux_cls_weight * sum(loss_fn(b, target) for b in aux)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            updates += 1
            ema_update(ema, model, recipe.ema_decay, updates)
            loss_sum += loss.detach() * len(index)
            correct += int((logits.argmax(1) == target).sum())
        if record_val_loss:
            ema.eval()
            with torch.no_grad():
                logits = torch.cat([forward_model(ema, v)[0] for v in val_x.split(recipe.batch_size)])
                val_loss = loss_fn(logits, labels['val']).item()
                val_accuracy = float(np.mean(logits.argmax(1).cpu().numpy() == y['val']))
        else:
            val_accuracy = float(np.mean(predict(ema, val_x, recipe.batch_size) == y['val']))
        lr = opt.param_groups[0]['lr']
        scheduler.step(val_accuracy)
        if val_accuracy > best:
            best, bad, best_epoch = val_accuracy, 0, epoch
            best_state = {name: value.detach().cpu().clone() for name, value in ema.state_dict().items()}
        else:
            bad += 1
        history.append(dict(epoch=epoch, train_loss=float(loss_sum) / len(train_x),
                            train_accuracy=correct / len(train_x), val_accuracy=val_accuracy,
                            lr=lr, seconds=time.perf_counter() - started))
        if record_val_loss:
            history[-1]["val_loss"] = val_loss
        log(f"[{info['label']}/{info['condition']}] epoch {epoch:3d}/{recipe.epochs} "
            f"loss={history[-1]['train_loss']:.4f} train_acc={history[-1]['train_accuracy']:.4f} "
            f"val_acc={val_accuracy:.5f} lr={lr:g} ({history[-1]['seconds']:.1f}s)")
        if bad >= recipe.patience:
            break
    model.load_state_dict(best_state)
    val_accuracy = float(np.mean(predict(model, val_x, recipe.batch_size) == y['val']))
    test_pred = predict(model, test_x, recipe.batch_size)
    torch.save(dict(model=model.state_dict(), model_kwargs=info.get('model_kwargs'), recipe=asdict(recipe),
                    class_names=class_names, mean=mean, std=std), out_dir / 'best.pt')
    np.savez_compressed(out_dir / 'predictions.npz', y_true=y['test'], y_pred=test_pred)
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(confusion, (y['test'], test_pred), 1)
    metrics = dict(info, recipe=asdict(recipe), n_parameters=sum(p.numel() for p in model.parameters()),
                   epochs_run=len(history), best_epoch=best_epoch, best_val_accuracy=best,
                   val_accuracy=val_accuracy, test_accuracy=float(np.mean(test_pred == y['test'])),
                   test_macro_f1=float(f1_score(y['test'], test_pred, average='macro')),
                   test_per_class_accuracy=(np.diag(confusion) / np.maximum(confusion.sum(1), 1)).tolist(),
                   test_confusion=confusion.tolist(), history=history)
    (out_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    return metrics
