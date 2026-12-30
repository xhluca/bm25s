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


def _first_indices_equal(array, value, count):
    # Read the array in growing chunks, since the first matches are often near the start
    found = []
    start, size = 0, 1024
    while count > 0 and start < len(array):
        chunk_ind = np.flatnonzero(array[start : start + size] == value)[:count]
        found.append(chunk_ind + start)
        count -= len(chunk_ind)
        start, size = start + size, size * 4
    return np.concatenate(found)


def _topk_numpy(query_scores, k, sorted):
    all_scores = query_scores = np.asarray(query_scores)
    num_scores = len(query_scores)
    # https://stackoverflow.com/questions/65038206/how-to-get-indices-of-top-k-values-from-a-numpy-array
    # np.argpartition is faster than np.argsort, but do not return the values in order. It also
    # places the (k+1)-th highest score, to know if scores tied with the k-th one are left out
    kth = [-k - 1, -k] if 0 < k < num_scores else -k
    all_partitioned_ind = np.argpartition(query_scores, kth)
    # Since lit's a single query, we can take the last k elements
    partitioned_ind = all_partitioned_ind.take(indices=range(-k, 0))
    # We use the newly selected indices to find the score of the top-k values
    partitioned_scores = np.take(query_scores, partitioned_ind)

    if 0 < k < num_scores:
        kth_score = partitioned_scores[0]
        if query_scores[all_partitioned_ind[-k - 1]] == kth_score:
            # argpartition picks arbitrary indices among tied scores: keep the lowest ones
            not_tied_ind = partitioned_ind[partitioned_scores != kth_score]
            tied_ind = _first_indices_equal(query_scores, kth_score, k - len(not_tied_ind))
            partitioned_ind = np.concatenate([not_tied_ind, tied_ind])
            partitioned_scores = np.take(query_scores, partitioned_ind)

    if sorted:
        # Since our top-k indices are not correctly ordered, we can sort them with argsort
        # only if sorted=True (otherwise we keep it in an arbitrary order)
        sorted_trunc_ind = np.flip(np.argsort(partitioned_scores))

        # We again use np.take_along_axis as we have an array of indices that we use to
        # decide which values to select
        ind = partitioned_ind[sorted_trunc_ind]
        query_scores = partitioned_scores[sorted_trunc_ind]

        is_new_score = query_scores[1:] != query_scores[:-1]
        if not is_new_score.all():
            # Order tied scores by ascending index: number the groups of tied scores, then sort
            # by group and index at once
            group_offset = np.zeros(len(ind), dtype=np.int64)
            np.cumsum(is_new_score, out=group_offset[1:])
            group_offset *= len(all_scores)
            ind = np.sort(group_offset + ind) - group_offset
            query_scores = np.take(all_scores, ind)

    else:
        ind = partitioned_ind
        query_scores = partitioned_scores

    return query_scores, ind


def _topk_jax(query_scores, k):
    topk_scores, topk_indices = jax.lax.top_k(query_scores, k)
    topk_scores = np.asarray(topk_scores)
    topk_indices = np.asarray(topk_indices)

    return topk_scores, topk_indices


def topk(query_scores, k, backend="auto", sorted=True):
    """
    This function is used to retrieve the top-k results for a single query. It will only work
    on a 1-dimensional array of scores.

    If sorted=True, the results are ordered by descending score, then by ascending index. If
    sorted=False, their order is not specified, but the same results are selected.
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
