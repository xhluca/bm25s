from operator import index

import numpy as np

try:
    import jax.lax
except (ImportError, RuntimeError):
    JAX_IS_AVAILABLE = False
else:
    JAX_IS_AVAILABLE = True
    # if JAX is available, we need to initialize it with a dummy scores and capture
    # any output to avoid it from saying that gpu is not available
    _ = jax.lax.top_k(np.array([0] * 5), 1)


def _topk_numpy(query_scores, k, sorted):
    query_scores = np.asarray(query_scores)
    if query_scores.ndim != 1:
        raise ValueError("query_scores must be one-dimensional")
    n = len(query_scores)
    k = min(int(k) if isinstance(k, np.bool_) else index(k), n)
    if k == 0:
        return query_scores[:0], np.empty(0, dtype=np.intp)
    if k == n:
        indices = np.arange(n)
        if not sorted:
            return query_scores.copy(), indices
        selected = indices
        scores = query_scores
        has_nan = np.isnan(scores.min())
    else:
        boundary = n - k - 1
        indexes = np.argpartition(query_scores, boundary)
        selected = indexes[boundary + 1 :]
        scores = query_scores[selected]
        lowest = scores.min()
        has_nan = np.isnan(lowest)
        if has_nan:
            # Partition puts NaNs last. Rank every score when one reaches the
            # candidate set, so finite scores can displace those NaNs.
            selected = np.arange(n)
            scores = query_scores
        else:
            threshold = query_scores[indexes[boundary]]
            if lowest == threshold:
                higher = selected[scores > threshold]
                ties = np.flatnonzero(query_scores == threshold)
                selected = np.concatenate((higher, ties[: k - len(higher)]))
                scores = query_scores[selected]

    if sorted or len(selected) != k:
        # Sort ascending with descending indices and reverse the result.
        # Never negate scores: signed minima, unsigned values and booleans
        # cannot safely be ordered that way.
        if has_nan:
            order = np.lexsort((-selected, scores, ~np.isnan(scores)))[::-1][:k]
        elif k == n:
            # Full selection already has ascending indices. Stable sorting
            # from the end preserves the index order after reversing.
            order = n - 1 - np.argsort(scores[::-1], kind="stable")[::-1]
        else:
            order = np.lexsort((-selected, scores))[::-1]
        selected = selected[order]
        scores = scores[order]
    return scores, selected


def _topk_jax(query_scores, k):
    topk_scores, topk_indices = jax.lax.top_k(query_scores, k)
    topk_scores = np.asarray(topk_scores)
    topk_indices = np.asarray(topk_indices)

    return topk_scores, topk_indices


def topk(query_scores, k, backend="auto", sorted=True):
    """Return scores and indices for the top k entries of a 1-D score array.

    The NumPy backend accepts array-like inputs and orders scores in
    descending order, with ascending indices for ties and NaNs last.
    With NumPy, ``sorted=False`` selects the same entries in an
    unspecified order. The JAX backend follows ``jax.lax.top_k``.
    """
    if backend == "auto":
        # if jax.lax is available, use it to speed up selection, otherwise use numpy
        backend = "jax" if JAX_IS_AVAILABLE else "numpy"
    
    if backend not in ["numpy", "jax"]:
        raise ValueError("Invalid backend. Please choose from 'numpy' or 'jax'.")
    elif backend == "jax":
        if not JAX_IS_AVAILABLE:
            raise ImportError("JAX is not available. Please install JAX with `pip install jax[cpu]` to use this backend.")
        return _topk_jax(query_scores, k)
    else:
        if k < 0:
            raise ValueError(f"k must be a non-negative integer, but got {k}.")
        return _topk_numpy(query_scores, k, sorted)
