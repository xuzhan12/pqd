import numpy as np


def imf_frequency_energy(imfs, fs):
    n = imfs.shape[1]
    f = np.fft.rfftfreq(n, d=1 / fs)
    fc, en = [], []
    for imf in imfs:
        X = np.fft.rfft(imf)
        p = np.abs(X) ** 2 + 1e-12
        fc.append(np.sum(f * p) / np.sum(p))
        en.append(np.sum(imf ** 2))
    return np.array(fc), np.array(en)


def partition_energy_threshold(fc, en):
    f_th = np.sum(fc * en) / (np.sum(en) + 1e-12)
    low = np.where(fc <= f_th)[0]
    high = np.where(fc > f_th)[0]
    return low, high, f_th


def partition_energy_frequency_coupling(fc, en):
    fc_span = np.ptp(fc) + 1e-12
    en_span = np.ptp(en) + 1e-12
    fn = (fc - np.min(fc)) / fc_span
    en_n = (en - np.min(en)) / en_span
    score = fn * en_n
    order = np.argsort(score)
    m = len(order) // 2
    return order[:m], order[m:], score
