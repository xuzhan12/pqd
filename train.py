import copy
from itertools import cycle
import os
import random
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from config import CFG
from models.amvmd import adaptive_vmd
from models.dual_dann import DualBranchDANN
from utils.frequency_partition import (
    imf_frequency_energy,
    partition_energy_threshold,
    partition_energy_frequency_coupling,
)
from utils.visualization import plot_confusion


def seed_all(s=42):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def _feature_cache_paths(split, method):
    os.makedirs(CFG.data_dir, exist_ok=True)
    tag = f"{CFG.feature_cache_tag}_k{CFG.k_imf}_a{int(CFG.vmd_alpha)}_{CFG.vmd_mode}_o{CFG.vmd_order}"
    return (
        f"{CFG.data_dir}/seq_low_{split}_{method}_{tag}.npy",
        f"{CFG.data_dir}/seq_high_{split}_{method}_{tag}.npy",
        f"{CFG.data_dir}/feat_fc_{split}_{method}_{tag}.npy",
    )


def build_features(X, method='threshold'):
    lowf, highf, fcs = [], [], []
    for x in tqdm(X, desc='feature build'):
        imfs = adaptive_vmd(x, fs=CFG.fs, K=CFG.k_imf, alpha=CFG.vmd_alpha, mode=CFG.vmd_mode, order=CFG.vmd_order)
        fc, en = imf_frequency_energy(imfs, CFG.fs)
        fcs.append(fc)
        if method == 'coupling':
            li, hi, _ = partition_energy_frequency_coupling(fc, en)
        else:
            li, hi, _ = partition_energy_threshold(fc, en)
        if len(li) == 0:
            li = [0]
        if len(hi) == 0:
            hi = [-1]
        lowf.append(np.sum(imfs[li], axis=0).astype(np.float32))
        highf.append(np.sum(imfs[hi], axis=0).astype(np.float32))
    return np.array(lowf, np.float32), np.array(highf, np.float32), np.array(fcs)


def build_or_load_features(X, split, method='threshold', force_rebuild=False):
    lp, hp, fp = _feature_cache_paths(split, method)
    if (not force_rebuild) and os.path.exists(lp) and os.path.exists(hp) and os.path.exists(fp):
        print(f"[cache] load features: {split}/{method}")
        return np.load(lp), np.load(hp), np.load(fp)
    print(f"[cache] build features: {split}/{method}")
    l, h, f = build_features(X, method=method)
    np.save(lp, l)
    np.save(hp, h)
    np.save(fp, f)
    return l, h, f


def fit_and_apply_standardize(x_train, x_val):
    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True) + 1e-6
    return (x_train - mean) / std, (x_val - mean) / std, mean.squeeze(0), std.squeeze(0)


def _filter_by_snr(X, y, snr, smin, smax):
    m = (snr >= smin) & (snr <= smax)
    return X[m], y[m], snr[m]


def _focal_ce(logits, target, ce, gamma=1.5):
    base = ce(logits, target)
    pt = torch.exp(-base)
    return ((1 - pt) ** gamma * base).mean()


def _ema_update(ema_model, model, decay):
    with torch.no_grad():
        msd = model.state_dict()
        for k, v in ema_model.state_dict().items():
            if k in msd and v.dtype.is_floating_point:
                v.mul_(decay).add_(msd[k], alpha=1.0 - decay)


def run_train(ablation=None):
    seed_all(CFG.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    Xtr = np.load(f'{CFG.data_dir}/X_train.npy')
    ytr = np.load(f'{CFG.data_dir}/y_train.npy')
    str_snr = np.load(f'{CFG.data_dir}/snr_train.npy')
    Xv = np.load(f'{CFG.data_dir}/X_val.npy')
    yv = np.load(f'{CFG.data_dir}/y_val.npy')
    sv = np.load(f'{CFG.data_dir}/snr_val.npy')

    if CFG.strong_domain_shift:
        Xsrc, ysrc, ssrc = _filter_by_snr(Xtr, ytr, str_snr, CFG.train_snr_min, CFG.train_snr_max)
        Xtgt, _, stgt = _filter_by_snr(Xtr, ytr, str_snr, CFG.test_snr_min, CFG.test_snr_max)
        Xtr, ytr, str_snr = Xsrc, ysrc, ssrc
        Xv_src, yv_src, sv_src = _filter_by_snr(Xv, yv, sv, CFG.train_snr_min, CFG.train_snr_max)
        Xv_tgt, yv_tgt, sv_tgt = _filter_by_snr(Xv, yv, sv, CFG.val_target_snr_min, CFG.val_target_snr_max)
        Xv, yv, sv = Xv_src, yv_src, sv_src
        print(f"[domain-shift] source train SNR in [{CFG.train_snr_min}, {CFG.train_snr_max}] -> {len(ytr)} samples")
        print(f"[domain-shift] target train SNR in [{CFG.test_snr_min}, {CFG.test_snr_max}] -> {len(Xtgt)} samples")
        print(f"[domain-shift] val-source SNR in [{CFG.train_snr_min}, {CFG.train_snr_max}] -> {len(yv)} samples")
        print(f"[domain-shift] val-target SNR in [{CFG.val_target_snr_min}, {CFG.val_target_snr_max}] -> {len(yv_tgt)} samples")
    else:
        Xtgt = np.empty((0, Xtr.shape[1]), dtype=Xtr.dtype)
        Xv_tgt = np.empty((0, Xv.shape[1]), dtype=Xv.dtype); yv_tgt = np.empty((0,), dtype=yv.dtype)

    method = 'threshold' if ablation == 'no_energy_freq' else 'coupling'
    ltr, htr, _ = build_or_load_features(Xtr, split='train', method=method, force_rebuild=True)
    lv, hv, _ = build_or_load_features(Xv, split='val', method=method, force_rebuild=True)
    if CFG.strong_domain_shift and len(Xtgt) > 0:
        lt, ht, _ = build_or_load_features(Xtgt, split='target', method=method, force_rebuild=True)
    else:
        lt, ht = np.empty((0, ltr.shape[1]), np.float32), np.empty((0, htr.shape[1]), np.float32)
    if CFG.strong_domain_shift and len(Xv_tgt) > 0:
        lvt, hvt, _ = build_or_load_features(Xv_tgt, split='val_target', method=method, force_rebuild=True)
    else:
        lvt, hvt = np.empty((0, ltr.shape[1]), np.float32), np.empty((0, htr.shape[1]), np.float32)

    ltr, lv, lmean, lstd = fit_and_apply_standardize(ltr, lv)
    htr, hv, hmean, hstd = fit_and_apply_standardize(htr, hv)
    if len(lt) > 0:
        lt = (lt - lmean) / (lstd + 1e-6)
        ht = (ht - hmean) / (hstd + 1e-6)
    if len(lvt) > 0:
        lvt = (lvt - lmean) / (lstd + 1e-6)
        hvt = (hvt - hmean) / (hstd + 1e-6)
    np.savez(f'{CFG.data_dir}/feature_scaler.npz', lmean=lmean, lstd=lstd, hmean=hmean, hstd=hstd)

    dtr = np.zeros(len(ytr), dtype=np.int64)

    m = DualBranchDANN(in_dim=ltr.shape[1], feat_dim=CFG.hidden_dim, n_classes=CFG.n_classes, dropout=CFG.dropout).to(device)
    ema_model = copy.deepcopy(m).eval()

    opt = torch.optim.Adam(m.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=3, min_lr=CFG.min_lr)

    if CFG.use_class_weight:
        cls_counts = np.bincount(ytr, minlength=CFG.n_classes).astype(np.float32)
        cls_w = cls_counts.sum() / (cls_counts + 1e-6)
        cls_w = cls_w / cls_w.mean()
        cls_w = torch.tensor(cls_w, dtype=torch.float32, device=device)
        ce = torch.nn.CrossEntropyLoss(weight=cls_w, reduction='none', label_smoothing=0.02)
    else:
        ce = torch.nn.CrossEntropyLoss(reduction='none', label_smoothing=0.02)

    # Domain classifier is binary; must not reuse 27-class weighting
    ce_dom = torch.nn.CrossEntropyLoss(reduction='mean')

    writer = SummaryWriter(CFG.log_dir)

    tr_loader = DataLoader(TensorDataset(torch.tensor(ltr), torch.tensor(htr), torch.tensor(ytr), torch.tensor(dtr)), batch_size=CFG.batch_size, shuffle=True)
    if len(lt) > 0:
        dt = np.ones(len(lt), dtype=np.int64)
        tgt_loader = DataLoader(TensorDataset(torch.tensor(lt), torch.tensor(ht), torch.tensor(dt)), batch_size=CFG.batch_size, shuffle=True)
    else:
        tgt_loader = None
    va_loader = DataLoader(TensorDataset(torch.tensor(lv), torch.tensor(hv), torch.tensor(yv)), batch_size=CFG.batch_size)
    if len(lvt) > 0:
        va_tgt_loader = DataLoader(TensorDataset(torch.tensor(lvt), torch.tensor(hvt), torch.tensor(yv_tgt)), batch_size=CFG.batch_size)
    else:
        va_tgt_loader = None

    best, bad = 0.0, 0
    os.makedirs(os.path.dirname(CFG.ckpt_path), exist_ok=True)

    for ep in range(CFG.epochs):
        m.train(); train_loss = 0.0; train_correct = 0; train_total = 0
        domain_on = (ep + 1) > CFG.domain_warmup_epochs and ablation != 'no_dann'
        if domain_on:
            grl_pos = min(1.0, (ep + 1 - CFG.domain_warmup_epochs) / max(CFG.grl_ramp_epochs, 1))
            lambda_grl = CFG.grl_start + (CFG.grl_max - CFG.grl_start) * grl_pos
            ramp_pos = min(1.0, (ep + 1 - CFG.domain_warmup_epochs) / max(CFG.domain_ramp_epochs, 1))
            domain_w = CFG.lambda_domain * ramp_pos
        else:
            lambda_grl = 0.0; domain_w = 0.0

        tgt_iter = cycle(tgt_loader) if (tgt_loader is not None) else None
        for xl, xh, y, dom in tr_loader:
            xl, xh, y, dom = xl.to(device), xh.to(device), y.to(device), dom.to(device)
            o = m(xl, xh, float(lambda_grl) if domain_on else 0.0)
            loss_cls = _focal_ce(o['logits'], y, ce, gamma=CFG.focal_gamma) if CFG.use_focal_loss else ce(o['logits'], y).mean()
            loss_aux = (_focal_ce(o['low_logits'], y, ce, gamma=CFG.focal_gamma) + _focal_ce(o['high_logits'], y, ce, gamma=CFG.focal_gamma)) if CFG.use_focal_loss else (ce(o['low_logits'], y).mean() + ce(o['high_logits'], y).mean())
            loss = loss_cls + CFG.aux_cls_weight * loss_aux
            if domain_on:
                dom_loss = ce_dom(o['dom_low'], dom) + ce_dom(o['dom_high'], dom)
                if tgt_iter is not None:
                    xtl, xth, dtt = next(tgt_iter)
                    xtl, xth, dtt = xtl.to(device), xth.to(device), dtt.to(device)
                    ot = m(xtl, xth, float(lambda_grl))
                    dom_loss = dom_loss + ce_dom(ot['dom_low'], dtt) + ce_dom(ot['dom_high'], dtt)
                loss += domain_w * dom_loss
            opt.zero_grad(); loss.backward(); opt.step()
            _ema_update(ema_model, m, CFG.ema_decay)
            train_loss += loss.item() * len(y)
            train_correct += (o['logits'].argmax(1) == y).sum().item(); train_total += len(y)

        eval_model = ema_model
        eval_model.eval(); val_correct = 0; val_total = 0; y_true=[]; y_pred=[]
        with torch.no_grad():
            for xl, xh, y in va_loader:
                o = eval_model(xl.to(device), xh.to(device), 0.0)
                p_ = o['logits'].argmax(1).cpu().numpy()
                val_correct += (p_ == y.numpy()).sum(); val_total += len(y)
                y_true.extend(y.numpy().tolist()); y_pred.extend(p_.tolist())

        val_src_acc = val_correct / max(val_total, 1)
        val_tgt_acc = val_src_acc
        if va_tgt_loader is not None:
            vt_correct = 0; vt_total = 0
            with torch.no_grad():
                for xl, xh, y in va_tgt_loader:
                    o = eval_model(xl.to(device), xh.to(device), 0.0)
                    p_ = o['logits'].argmax(1).cpu().numpy()
                    vt_correct += (p_ == y.numpy()).sum(); vt_total += len(y)
            val_tgt_acc = vt_correct / max(vt_total, 1)

        train_epoch_loss = train_loss / max(train_total, 1); train_epoch_acc = train_correct / max(train_total, 1); val_acc = val_tgt_acc if va_tgt_loader is not None else val_src_acc
        writer.add_scalar('train/loss', train_epoch_loss, ep); writer.add_scalar('train/acc', train_epoch_acc, ep); writer.add_scalar('val/acc', val_acc, ep); writer.add_scalar('val/src_acc', val_src_acc, ep); writer.add_scalar('val/tgt_acc', val_tgt_acc, ep)
        writer.add_scalar('train/grl_lambda', lambda_grl, ep); writer.add_scalar('train/domain_weight', domain_w, ep); writer.add_scalar('train/lr', opt.param_groups[0]['lr'], ep)
        print(f"Epoch [{ep + 1}/{CFG.epochs}] train_loss={train_epoch_loss:.6f} train_acc={train_epoch_acc:.6f} val_acc={val_acc:.6f} lambda={lambda_grl:.4f} domain_w={domain_w:.4f} lr={opt.param_groups[0]['lr']:.2e}")
        scheduler.step(val_acc)
        if val_acc > best:
            best = val_acc; bad = 0; torch.save(ema_model.state_dict(), CFG.ckpt_path); os.makedirs('figures', exist_ok=True)
            plot_confusion(np.array(y_true), np.array(y_pred), 'figures/confusion_val_best.png')
        else:
            bad += 1
        if bad >= CFG.patience:
            print(f"Early stopping at epoch {ep + 1}, best_val_acc={best:.6f}")
            break
    writer.close(); return best
