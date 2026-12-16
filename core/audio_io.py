"""
Reading and preparing WAV files (assignment step 1).

Every other module receives a signal from here as a pair (signal, fs):

* signal : 1D numpy array of floats in [-1, 1] (mono)
* fs     : sampling rate in Hz (samples per second)

All songs and clips must share the same sampling rate, otherwise the same
frequency index k would mean different frequencies in Hz (f_k = k * fs / N)
and the fingerprints would not match. load_wav therefore converts every file
to TARGET_FS.
"""

from math import gcd

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

# Common sampling rate for the whole project (the assignment suggests 8000 Hz).
TARGET_FS = 8000


def to_float(x):
    """
    Convert integer PCM samples to floats in the range [-1, 1].

    WAV files usually store integers (e.g. int16: -32768..32767). Dividing by
    the largest possible value puts every file on the same scale, whatever
    its bit depth.

    Parameters
    ----------
    x : np.ndarray
        Samples as returned by scipy.io.wavfile.read.

    Returns
    -------
    np.ndarray of float64, same shape as x.
    """
    if x.dtype == np.uint8:
        # 8-bit WAV is unsigned: 0..255 with silence at 128.
        return (x.astype(np.float64) - 128.0) / 128.0
    if np.issubdtype(x.dtype, np.integer):
        # int16 -> divide by 2^15, int32 -> divide by 2^31.
        return x.astype(np.float64) / float(np.iinfo(x.dtype).max + 1)
    # Float WAV files are already in [-1, 1].
    return x.astype(np.float64)


def to_mono(x):
    """
    Turn a stereo (or multi-channel) signal into mono.

    scipy returns shape (num_samples,) for mono and (num_samples, channels)
    for stereo. We average the channels, as in the assignment's example.

    Parameters
    ----------
    x : np.ndarray, shape (L,) or (L, C)

    Returns
    -------
    np.ndarray, shape (L,)
    """
    if x.ndim == 2:
        return x.mean(axis=1)
    return x


def resample(x, fs_in, fs_out):
    """
    Change the sampling rate of a signal from fs_in to fs_out.

    Uses scipy.signal.resample_poly (polyphase filtering, no FFT): it
    upsamples by `up`, low-pass filters to avoid aliasing and downsamples by
    `down`, with up/down = fs_out/fs_in reduced to lowest terms.
    Example: 44100 -> 8000 gives up = 80, down = 441.

    Parameters
    ----------
    x : np.ndarray, shape (L,)
    fs_in, fs_out : int

    Returns
    -------
    np.ndarray, shape about (L * fs_out / fs_in,)
    """
    if fs_in == fs_out:
        return x
    g = gcd(fs_in, fs_out)
    return resample_poly(x, fs_out // g, fs_in // g)


def load_wav(path, target_fs=TARGET_FS):
    """
    Read a WAV file and return a clean mono float signal.

    Steps: read with scipy.io.wavfile -> integers to floats in [-1, 1]
    -> stereo to mono -> resample to target_fs (if needed).

    Parameters
    ----------
    path : str or file-like
        WAV file to read (a file object also works, e.g. a Streamlit upload).
    target_fs : int or None
        Sampling rate to convert to. None keeps the file's own rate.

    Returns
    -------
    signal : np.ndarray, shape (L,), float64
    fs : int
        Sampling rate of the returned signal.
    """
    fs, x = wavfile.read(path)
    x = to_mono(to_float(x))
    if target_fs is not None and fs != target_fs:
        x = resample(x, fs, target_fs)
        fs = target_fs
    return x, int(fs)


def cut(signal, fs, start_s, dur_s):
    """
    Cut a clip out of a signal (used to make test clips of 3-6 s).

    Parameters
    ----------
    signal : np.ndarray, shape (L,)
    fs : int
        Sampling rate in Hz.
    start_s : float
        Start time of the clip in seconds.
    dur_s : float
        Length of the clip in seconds.

    Returns
    -------
    np.ndarray
        Samples from round(start_s*fs) to round((start_s+dur_s)*fs).

    Raises
    ------
    ValueError
        If the requested clip does not fit inside the signal.
    """
    start = int(round(start_s * fs))
    end = start + int(round(dur_s * fs))
    if start < 0 or end > len(signal):
        raise ValueError(
            f"clip {start_s}s + {dur_s}s does not fit in a signal of "
            f"{len(signal) / fs:.2f}s"
        )
    return signal[start:end].copy()


def save_wav(path, signal, fs):
    """
    Write a float signal in [-1, 1] to a 16-bit mono WAV file.

    Values outside [-1, 1] (e.g. after raising the volume) are clipped,
    as a real recording would be.

    Parameters
    ----------
    path : str
    signal : np.ndarray, shape (L,)
    fs : int
    """
    clipped = np.clip(signal, -1.0, 1.0)
    wavfile.write(path, int(fs), (clipped * 32767).astype(np.int16))
