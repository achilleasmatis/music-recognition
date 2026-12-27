"""
Spectrogram: which frequencies are present at each moment (assignment step 2).

The signal is cut into overlapping windows of N = 256 samples, each one
starting H = 128 samples after the previous one. Our own DFT is applied to
every window and the magnitudes are placed side by side in a 2D array S:

    S[k, m] = A_k = |X_k| of window m

* row k    -> frequency  f_k = k * fs / N  (Hz)
* column m -> time       t_m = m * H / fs  (seconds)
"""

import numpy as np
from matplotlib.figure import Figure

from core.dft import dft_magnitude_half

# Window length and hop given by the assignment, in samples.
WINDOW = 256
HOP = 128


def spectrogram(signal, N=WINDOW, H=HOP):
    """
    Compute the magnitude spectrogram of a signal.

    Parameters
    ----------
    signal : np.ndarray, shape (L,)
        Mono signal, as returned by core.audio_io.load_wav.
    N : int
        Window length in samples (even).
    H : int
        Hop: samples between the starts of two consecutive windows.

    Returns
    -------
    S : np.ndarray, shape (N//2 + 1, M), float
        S[k, m] is the magnitude of frequency k in window m. The number of
        windows is M = 1 + floor((L - N) / H). Samples left over at the end
        that do not fill a whole window are ignored.

    Raises
    ------
    ValueError
        If the signal is shorter than one window.
    """
    signal = np.asarray(signal)
    L = len(signal)
    if L < N:
        raise ValueError(f"signal has {L} samples, but one window needs {N}")

    M = 1 + (L - N) // H
    # Window m holds the samples m*H, ..., m*H + N - 1. One window per row.
    windows = np.array([signal[m * H : m * H + N] for m in range(M)])
    # The DFT gives one row per window; transpose so that rows are frequencies.
    return dft_magnitude_half(windows).T


def freq_axis(fs, N=WINDOW):
    """
    Frequencies f_k = k * fs / N in Hz, for the rows k = 0, ..., N/2 of S.

    Parameters
    ----------
    fs : int
        Sampling rate in Hz.
    N : int
        Window length in samples.

    Returns
    -------
    np.ndarray, shape (N//2 + 1,)
    """
    return np.arange(N // 2 + 1) * fs / N


def time_axis(M, fs, H=HOP):
    """
    Start times t_m = m * H / fs in seconds, for the columns m of S.

    Parameters
    ----------
    M : int
        Number of windows (columns of S).
    fs : int
        Sampling rate in Hz.
    H : int
        Hop in samples.

    Returns
    -------
    np.ndarray, shape (M,)
    """
    return np.arange(M) * H / fs


def plot_spectrogram(S, fs, peaks=None, H=HOP, log_scale=True):
    """
    Draw a spectrogram: time (s) across, frequency (Hz) up, colour = A_k.

    Parameters
    ----------
    S : np.ndarray, shape (N//2 + 1, M)
        Output of spectrogram().
    fs : int
        Sampling rate in Hz.
    peaks : list of (k, m), optional
        Points to mark on top of the image (from core.fingerprint).
    H : int
        Hop used to compute S, needed for the time axis.
    log_scale : bool
        True shows decibels relative to the loudest point, so that quiet
        sounds are visible too. False shows the magnitudes A_k themselves.

    Returns
    -------
    matplotlib.figure.Figure
        Use fig.savefig(path) in scripts or st.pyplot(fig) in the app.
    """
    N = 2 * (S.shape[0] - 1)                # because S has N/2 + 1 rows
    t = time_axis(S.shape[1], fs, H)
    f = freq_axis(fs, N)

    if log_scale:
        # 0 dB = loudest point. Anything below -80 dB is drawn as -80 dB,
        # which also avoids log10(0). `or 1.0` covers a completely silent S.
        loudest = S.max() or 1.0
        image = 20 * np.log10(np.maximum(S / loudest, 1e-4))
        label = "Magnitude (dB, relative to max)"
    else:
        image = S
        label = "Magnitude $A_k$"

    fig = Figure(figsize=(10, 4), layout="constrained")
    ax = fig.subplots()
    mesh = ax.pcolormesh(t, f, image, shading="nearest", cmap="magma")
    fig.colorbar(mesh, ax=ax, label=label)

    if peaks:
        ax.scatter(
            [t[m] for k, m in peaks],
            [f[k] for k, m in peaks],
            s=12, facecolors="none", edgecolors="cyan", linewidths=0.8,
        )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title("Spectrogram")
    return fig
