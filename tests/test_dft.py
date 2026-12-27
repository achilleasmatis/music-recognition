"""
Tests for core/dft.py.

np.fft is used ONLY here, as a trusted reference to check our own DFT.
It is never used in the solution itself (core/).

Run from the project's root folder with:  python -m pytest
"""

import numpy as np
import pytest

from core.dft import dft, dft_loop, dft_magnitude_half, dft_matrix

FS = 8000   # sampling rate in Hz
N = 256     # window length in samples


@pytest.fixture
def random_window():
    """One window of N random samples in [-1, 1] (same values every run)."""
    rng = np.random.default_rng(seed=0)
    return rng.uniform(-1.0, 1.0, size=N)


def test_loop_matches_numpy(random_window):
    """The double loop gives the same coefficients as np.fft.fft."""
    assert np.allclose(dft_loop(random_window), np.fft.fft(random_window))


def test_matrix_matches_numpy(random_window):
    """The matrix version gives the same coefficients as np.fft.fft."""
    assert np.allclose(dft(random_window), np.fft.fft(random_window))


def test_loop_and_matrix_agree(random_window):
    """Our two versions of the definition agree with each other."""
    assert np.allclose(dft_loop(random_window), dft(random_window))


def test_many_windows_at_once():
    """A 2D input (one window per row) equals transforming each row alone."""
    rng = np.random.default_rng(seed=1)
    windows = rng.uniform(-1.0, 1.0, size=(5, N))
    together = dft(windows)
    assert together.shape == (5, N)
    for m in range(5):
        assert np.allclose(together[m], dft(windows[m]))


@pytest.mark.parametrize("k", [1, 14, 32, 100])
def test_pure_sine_peaks_at_its_bin(k):
    """
    A sine of frequency f = k*fs/N gives one peak, at bin k.

    Such a sine makes exactly k cycles in the window, so its magnitude is
    N/2 at bin k and (up to rounding error) 0 at every other bin.
    """
    f = k * FS / N
    t = np.arange(N) / FS
    A = dft_magnitude_half(np.sin(2 * np.pi * f * t))

    expected = np.zeros(N // 2 + 1)
    expected[k] = N / 2
    assert np.allclose(A, expected, atol=1e-9)


def test_constant_signal_is_only_in_bin_zero():
    """A signal that never oscillates has energy only at k = 0 (0 Hz)."""
    A = dft_magnitude_half(np.ones(N))
    assert np.isclose(A[0], N)
    assert np.allclose(A[1:], 0.0, atol=1e-9)


def test_magnitude_half_keeps_129_bins(random_window):
    """For N = 256 we keep k = 0..128, i.e. the first half of |X_k|."""
    A = dft_magnitude_half(random_window)
    assert A.shape == (129,)
    assert np.allclose(A, np.abs(np.fft.fft(random_window))[:129])


def test_matrix_is_cached_and_read_only():
    """The DFT matrix is built once and cannot be modified by accident."""
    W = dft_matrix(N)
    assert dft_matrix(N) is W
    with pytest.raises(ValueError):
        W[0, 0] = 5
