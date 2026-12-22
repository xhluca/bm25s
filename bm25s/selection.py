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
    """Return the top-k scores and indices, breaking ties by ascending document index.

    This matches the behaviour of jax.lax.top_k so that results are consistent
    across backends (important for reproducibility).
    """
    n = query_scores.shape[0]
    if k == 0:
        return query_scores[:0], np.empty(0, dtype=np.intp)
    if np.isnan(query_scores).any():
        indices = np.arange(n)
        order = np.lexsort((indices, -query_scores))[:k]
        return query_scores[order], order
    if k >= n:
        # full ranking
        indices = np.arange(n)
        order = np.lexsort((indices, -query_scores))
        if not sorted:
            # still return the same set, but order is not guaranteed; we return sorted for consistency
            pass
        return query_scores[order][:k], order[:k]

    # Use argpartition to find a threshold efficiently
    partitioned_ind = np.argpartition(query_scores, -k)
    thresh = query_scores[partitioned_ind[-k]]

    # All documents strictly above the threshold must be included
    greater_mask = query_scores > thresh
    greater_ind = np.flatnonzero(greater_mask)

    # Among documents at the threshold, take the ones with the smallest indices
    # until we have exactly k documents
    tie_mask = query_scores == thresh
    tie_ind = np.flatnonzero(tie_mask)
    n_greater = greater_ind.shape[0]
    n_needed = k - n_greater
    # sort ties by index (already ascending from flatnonzero) and take the first n_needed
    selected_ties = tie_ind[:n_needed]

    selected = np.concatenate([greater_ind, selected_ties])

    if sorted:
        # sort the selected by score descending, then index ascending
        sel_scores = query_scores[selected]
        order = np.lexsort((selected, -sel_scores))
        final_ind = selected[order]
        final_scores = sel_scores[order]
    else:
        final_ind = selected
        final_scores = query_scores[selected]

    return final_scores, final_ind


def _topk_jax(query_scores, k):
    topk_scores, topk_indices = jax.lax.top_k(query_scores, k)
    topk_scores = np.asarray(topk_scores)
    topk_indices = np.asarray(topk_indices)

    return topk_scores, topk_indices


def topk(query_scores, k, backend="auto", sorted=True):
    """
    This function is used to retrieve the top-k results for a single query. It will only work
    on a 1-dimensional array of scores.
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
