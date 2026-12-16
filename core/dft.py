"""
Discrete Fourier Transform (DFT) written from its definition.

    X_k = sum_{n=0}^{N-1} x_n * exp(-2*pi*i*k*n / N),   k = 0, 1, ..., N-1

The assignment forbids np.fft / scipy.fft in the solution, so this module
uses only basic numpy operations (exp, arange, outer product, matrix product).

Two implementations of the same formula are provided:

* dft_loop   - a plain double loop over k and n. Easy to read, very slow
               (O(N^2) Python operations). Used to show the definition and
               to check the fast version.
* dft_matrix - builds the N x N "DFT matrix" W[k, n] = exp(-2*pi*i*k*n/N)
               once and computes X = W @ x. This is still the definition
               (each X_k is the dot product of row k of W with x), but the
               sum is done by numpy in C, so it is much faster.

dft() is the function the rest of the project should call; it uses the
matrix version.
"""

from functools import lru_cache

import numpy as np


def dft_loop(x):
    """
    Compute the DFT of a 1D signal with an explicit double loop.

    Parameters
    ----------
    x : array_like, shape (N,)
        Real or complex samples x_0, ..., x_{N-1}.

    Returns
    -------
    X : np.ndarray, shape (N,), complex
        The DFT coefficients X_0, ..., X_{N-1}.

    Notes
    -----
    Cost is N*N complex multiplications and additions, i.e. O(N^2).
    """
    x = np.asarray(x, dtype=complex)
    N = len(x)
    X = np.zeros(N, dtype=complex)
    for k in range(N):                      # one output coefficient per k
        total = 0.0 + 0.0j
        for n in range(N):                  # the sum over n from the definition
            angle = -2.0 * np.pi * k * n / N
            total += x[n] * np.exp(1j * angle)
        X[k] = total
    return X


@lru_cache(maxsize=None)
def dft_matrix(N):
    """
    Build the N x N DFT matrix W with W[k, n] = exp(-2*pi*i*k*n / N).

    The result is cached (lru_cache), so for the fixed window length
    N = 256 the matrix is built only once and then reused for every window.

    Parameters
    ----------
    N : int
        Window length (number of samples).

    Returns
    -------
    W : np.ndarray, shape (N, N), complex
        The DFT matrix. It is read-only, because the cached copy is shared.
    """
    n = np.arange(N)                        # column index n = 0..N-1
    k = n.reshape(N, 1)                     # row index k = 0..N-1 (as a column)
    W = np.exp(-2j * np.pi * k * n / N)     # broadcasting gives W[k, n]
    W.setflags(write=False)                 # protect the shared cached array
    return W


def dft(x):
    """
    Compute the DFT from the definition using the DFT matrix.

    X = W @ x, where W[k, n] = exp(-2*pi*i*k*n / N). This is exactly the sum
    in the definition, written as a matrix-vector product.

    Parameters
    ----------
    x : array_like, shape (N,) or (M, N)
        One signal of length N, or M signals (e.g. M windows of a song),
        one per row. In the 2D case every row is transformed separately.

    Returns
    -------
    X : np.ndarray, same shape as x, complex
        DFT coefficients, along the last axis.
    """
    x = np.asarray(x)
    N = x.shape[-1]
    W = dft_matrix(N)
    # For a single row: X = W @ x.
    # For many rows (windows as rows): each row r gives X_r = W @ x_r,
    # which for all rows at once is x @ W^T. W is symmetric (W[k,n] = W[n,k]),
    # so W^T = W and we can write x @ W for both cases.
    return x @ W


def dft_magnitude_half(x):
    """
    Magnitudes A_k = |X_k| for the non-negative frequencies k = 0, ..., N/2.

    For a real signal X_{N-k} is the complex conjugate of X_k, so the
    coefficients with k > N/2 carry no new information and are dropped.
    For N = 256 this keeps 129 values.

    Parameters
    ----------
    x : array_like, shape (N,) or (M, N)
        Real signal(s), N even.

    Returns
    -------
    A : np.ndarray, shape (N//2 + 1,) or (M, N//2 + 1), float
        Magnitudes |X_0|, ..., |X_{N/2}| (per row in the 2D case).
    """
    X = dft(x)
    N = X.shape[-1]
    return np.abs(X[..., : N // 2 + 1])
