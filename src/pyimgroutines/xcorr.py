"""One-dimensional cross-correlation utilities."""

import numpy as np
from scipy.signal import correlate


def normalized_xcorr(
    candidate: np.ndarray,
    template: np.ndarray,
    *,
    squared: bool = True,
    method: str = "fft",
) -> np.ndarray:
    """Return valid-mode normalized cross-correlation scores.

    Each output compares ``template`` with one full-length window of
    ``candidate``.

    Parameters
    ----------
    candidate : numpy.ndarray
        Real, finite, one-dimensional signal to search.
    template : numpy.ndarray
        Real, finite, one-dimensional template shorter than ``candidate``.
    squared : bool, default=True
        Return squared scores in [0, 1] when true; return signed scores in
        [-1, 1] when false.
    method : {"auto", "direct", "fft"}, default="fft"
        Correlation method passed to ``scipy.signal.correlate``.

    Returns
    -------
    numpy.ndarray
        One score per valid alignment, with length
        ``len(candidate) - len(template) + 1``. Zero-energy candidate windows
        have a NaN score.

    Raises
    ------
    TypeError
        If either input is non-numeric or complex, or ``squared`` is not bool.
    ValueError
        If an input is not 1D, contains non-finite values, the template is not
        shorter than the candidate, has zero energy, or ``method`` is invalid.

    Notes
    -----
    Inputs are used as-is; no mean or baseline is removed.

    For candidate length ``N`` and template length ``M``, alignment ``k`` uses
    the window ``w_k = candidate[k:k + M]``. Define::

        d_k = sum(w_k[j] * template[j] for j in range(M))
        E_w = sum(w_k[j]**2 for j in range(M))
        E_t = sum(template[j]**2 for j in range(M))
        r_k = d_k / sqrt(E_w * E_t)

    With ``squared=False``, the function returns the signed ``r_k``. With
    ``squared=True``, it returns ``r_k**2``. There are ``N - M + 1`` valid
    alignments.
    """
    candidate = np.asarray(candidate)
    template = np.asarray(template)

    if candidate.ndim != 1 or template.ndim != 1:
        raise ValueError("candidate and template must be one-dimensional")
    if not np.issubdtype(candidate.dtype, np.number) or not np.issubdtype(
        template.dtype, np.number
    ):
        raise TypeError("candidate and template must contain real numeric values")
    if np.iscomplexobj(candidate) or np.iscomplexobj(template):
        raise TypeError("candidate and template must be real")
    if not isinstance(squared, (bool, np.bool_)):
        raise TypeError("squared must be a bool")
    if method not in {"auto", "direct", "fft"}:
        raise ValueError("method must be 'auto', 'direct', or 'fft'")
    if not np.all(np.isfinite(candidate)) or not np.all(np.isfinite(template)):
        raise ValueError("candidate and template must contain only finite values")
    if template.size == 0 or template.size >= candidate.size:
        raise ValueError("template must be nonempty and shorter than candidate")

    candidate = candidate.astype(np.float64, copy=False)
    template = template.astype(np.float64, copy=False)
    template_energy = float(np.dot(template, template))
    if template_energy == 0:
        raise ValueError("template must have nonzero energy")

    # correlate(..., valid) supplies the dot product at each full fit position.
    numerator = correlate(candidate, template, mode="valid", method=method)

    # Prefix sums compute each candidate window's energy without another
    # correlation, keeping the normalization linear in candidate length.
    prefix_energy = np.empty(candidate.size + 1, dtype=np.float64)
    prefix_energy[0] = 0.0
    np.cumsum(candidate * candidate, out=prefix_energy[1:])
    window_energy = prefix_energy[template.size:] - prefix_energy[:-template.size]
    denominator_energy = template_energy * window_energy

    scores = np.full(numerator.shape, np.nan, dtype=np.float64)
    nonzero = denominator_energy > 0
    if squared:
        scores[nonzero] = (
            numerator[nonzero] ** 2 / denominator_energy[nonzero]
        )
        np.clip(scores, 0.0, 1.0, out=scores)
    else:
        scores[nonzero] = (
            numerator[nonzero] / np.sqrt(denominator_energy[nonzero])
        )
        np.clip(scores, -1.0, 1.0, out=scores)
    return scores
