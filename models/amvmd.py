import numpy as np
from scipy.signal import butter, filtfilt


def _bandpass(x, fs, low, high, order=4):
    nyq = fs / 2
    low = max(1e-3, low / nyq)
    high = min(0.999, high / nyq)
    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, x)


def _fast_decompose(signal, fs=6400, K=6, order=4):
    edges = np.linspace(1, fs / 2 - 1, K + 1)
    imfs = [_bandpass(signal, fs, edges[k], edges[k + 1], order=order) for k in range(K)]
    return np.asarray(imfs, dtype=np.float32)


def _iterative_vmd(signal, fs=6400, K=6, alpha=2000.0, tau=0.0, tol=1e-6, n_iter=200):
    _ = tau
    x = signal.astype(np.float64)
    N = len(x)
    x_mirror = np.concatenate([x[::-1], x, x[::-1]])
    T = len(x_mirror)
    freqs = np.fft.fftfreq(T, d=1 / fs)
    f_hat = np.fft.fft(x_mirror)
    u_hat = np.zeros((K, T), dtype=np.complex128)
    omega = np.linspace(0, fs / 2, K + 2)[1:-1]
    lambda_hat = np.zeros(T, dtype=np.complex128)
    for _ in range(n_iter):
        u_hat_prev = u_hat.copy()
        for k in range(K):
            sum_uk = np.sum(u_hat, axis=0) - u_hat[k]
            denom = 1.0 + alpha * (freqs - omega[k]) ** 2
            u_hat[k] = (f_hat - sum_uk - 0.5 * lambda_hat) / denom
            pos = freqs > 0
            power = np.abs(u_hat[k, pos]) ** 2
            if power.sum() > 0:
                omega[k] = np.sum(freqs[pos] * power) / np.sum(power)
        lambda_hat = lambda_hat + (np.sum(u_hat, axis=0) - f_hat)
        diff = np.sum(np.abs(u_hat - u_hat_prev) ** 2) / (np.sum(np.abs(u_hat_prev) ** 2) + 1e-12)
        if diff < tol:
            break
    u = np.fft.ifft(u_hat, axis=1).real
    return u[:, N:2 * N].astype(np.float32)


def adaptive_vmd(signal, fs=6400, K=6, alpha=2000.0, tau=0.0, tol=1e-6, n_iter=200, mode='fast', order=4):
    if mode == 'iterative':
        return _iterative_vmd(signal, fs=fs, K=K, alpha=alpha, tau=tau, tol=tol, n_iter=n_iter)
    return _fast_decompose(signal, fs=fs, K=K, order=order)
