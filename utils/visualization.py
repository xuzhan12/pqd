import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.manifold import TSNE


def plot_accuracy_snr(snr, correct, out):
    bins = np.arange(0, 41, 5)
    acc = []
    for i in range(len(bins) - 1):
        m = (snr >= bins[i]) & (snr < bins[i + 1])
        acc.append(correct[m].mean() if m.any() else 0)
    plt.figure(); plt.plot(bins[:-1], acc, marker='o'); plt.xlabel('SNR(dB)'); plt.ylabel('Accuracy'); plt.grid(); plt.savefig(out); plt.close()


def plot_confusion(y_true, y_pred, out):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 10))
    ConfusionMatrixDisplay(cm).plot(ax=ax, colorbar=False)
    plt.savefig(out); plt.close()


def plot_tsne(features, labels, out):
    z = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(features)
    plt.figure(figsize=(8, 6)); plt.scatter(z[:, 0], z[:, 1], c=labels, s=4, cmap='tab20'); plt.colorbar(); plt.savefig(out); plt.close()


def plot_imf_freq(fc_values, out):
    plt.figure(); plt.hist(fc_values.ravel(), bins=30); plt.xlabel('Center Frequency'); plt.ylabel('Count'); plt.savefig(out); plt.close()


def plot_attention(weights, out):
    plt.figure(); plt.plot(weights[:, 0], label='low'); plt.plot(weights[:, 1], label='high'); plt.legend(); plt.savefig(out); plt.close()
