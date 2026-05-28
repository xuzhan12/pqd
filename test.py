import os
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score

from config import CFG
from models.dual_dann import DualBranchDANN
from train import build_or_load_features
from utils.visualization import plot_accuracy_snr, plot_confusion, plot_tsne, plot_imf_freq, plot_attention


def _apply_saved_scaler(l, h):
    scaler = np.load(f'{CFG.data_dir}/feature_scaler.npz')
    l = (l - scaler['lmean']) / (scaler['lstd'] + 1e-6)
    h = (h - scaler['hmean']) / (scaler['hstd'] + 1e-6)
    return l, h


def _filter_by_snr(X, y, snr, smin, smax):
    m = (snr >= smin) & (snr <= smax)
    return X[m], y[m], snr[m]


def evaluate():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    Xt = np.load(f'{CFG.data_dir}/X_test.npy')
    yt = np.load(f'{CFG.data_dir}/y_test.npy')
    snr = np.load(f'{CFG.data_dir}/snr_test.npy')

    if CFG.strong_domain_shift:
        Xt, yt, snr = _filter_by_snr(Xt, yt, snr, CFG.test_snr_min, CFG.test_snr_max)
        print(f"[domain-shift] test SNR in [{CFG.test_snr_min}, {CFG.test_snr_max}] -> {len(yt)} samples")

    l, h, fcs = build_or_load_features(Xt, split='test', method='coupling', force_rebuild=True)
    l, h = _apply_saved_scaler(l, h)

    ds = DataLoader(TensorDataset(torch.tensor(l), torch.tensor(h), torch.tensor(yt)), batch_size=CFG.batch_size)
    m = DualBranchDANN(in_dim=l.shape[1], feat_dim=CFG.hidden_dim, n_classes=CFG.n_classes, dropout=CFG.dropout).to(device)
    m.load_state_dict(torch.load(CFG.ckpt_path, map_location=device))
    m.eval()

    y_pred, feats, att = [], [], []
    with torch.no_grad():
        for xl, xh, y in ds:
            o = m(xl.to(device), xh.to(device), 0.0)
            y_pred.extend(o['logits'].argmax(1).cpu().numpy())
            feats.append(o['fused'].cpu().numpy())
            att.append(o['att'].cpu().numpy())

    y_pred = np.array(y_pred)
    feats = np.vstack(feats)
    att = np.vstack(att)
    os.makedirs('figures', exist_ok=True)
    plot_accuracy_snr(snr, (y_pred == yt).astype(float), 'figures/acc_snr.png')
    plot_confusion(yt, y_pred, 'figures/confusion.png')
    plot_tsne(feats, yt, 'figures/tsne.png')
    plot_imf_freq(fcs, 'figures/imf_freq.png')
    plot_attention(att[:1000], 'figures/attention.png')
    print('Test accuracy:', accuracy_score(yt, y_pred))


if __name__ == '__main__':
    evaluate()
