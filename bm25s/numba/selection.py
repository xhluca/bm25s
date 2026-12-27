"""
Acknowledgement:
numba_unsorted_top_k is taken from retriv. The original code can be found at:
https://github.com/AmenRa/retriv/blob/v0.2.1/retriv/utils/numba_utils.py

numba_sorted_top_k was created based on numba_unsorted_top_k, but modified to use a heap to keep track of the top-k values.
"""

import numpy as np
from numba import njit


@njit(nogil=True)
def _numba_unsorted_top_k_legacy(array: np.ndarray, k: int):
    top_k_values = np.zeros(k, dtype=np.float32)
    top_k_indices = np.zeros(k, dtype=np.int32)

    min_value = 0.0
    min_value_idx = 0

    for i, value in enumerate(array):
        if value > min_value:
            top_k_values[min_value_idx] = value
            top_k_indices[min_value_idx] = i
            min_value_idx = top_k_values.argmin()
            min_value = top_k_values[min_value_idx]

    return top_k_values, top_k_indices


@njit(inline="always")
def _worse(value, index, other_value, other_index):
    return (
        value < other_value
        or (value == other_value and index > other_index)
        or (np.isnan(value) and (not np.isnan(other_value) or index > other_index))
    )


@njit(nogil=True)
def sift_down(values, indices, startpos, pos):
    new_value = values[pos]
    new_index = indices[pos]
    while pos > startpos:
        parentpos = (pos - 1) >> 1
        parent_value = values[parentpos]
        if _worse(new_value, new_index, parent_value, indices[parentpos]):
            values[pos] = parent_value
            indices[pos] = indices[parentpos]
            pos = parentpos
            continue
        break
    values[pos] = new_value
    indices[pos] = new_index


@njit(nogil=True)
def sift_up(values, indices, pos, length):
    startpos = pos
    new_value = values[pos]
    new_index = indices[pos]
    childpos = 2 * pos + 1
    while childpos < length:
        rightpos = childpos + 1
        if rightpos < length and _worse(
            values[rightpos], indices[rightpos], values[childpos], indices[childpos]
        ):
            childpos = rightpos
        values[pos] = values[childpos]
        indices[pos] = indices[childpos]
        pos = childpos
        childpos = 2 * pos + 1
    values[pos] = new_value
    indices[pos] = new_index
    sift_down(values, indices, startpos, pos)


@njit(nogil=True)
def heap_push(values, indices, value, index, length):
    values[length] = value
    indices[length] = index
    sift_down(values, indices, 0, length)


@njit(nogil=True)
def heap_pop(values, indices, length):
    return_value = values[0]
    return_index = indices[0]
    last_value = values[length - 1]
    last_index = indices[length - 1]
    values[0] = last_value
    indices[0] = last_index
    sift_up(values, indices, 0, length - 1)
    return return_value, return_index


@njit(nogil=True)
def _numba_sorted_top_k(array: np.ndarray, k: int, sorted=True):
    n = len(array)
    if k > n:
        k = n
    if k == 0:
        return np.empty(0, dtype=array.dtype), np.empty(0, dtype=np.int32)

    if k == n:
        if not sorted:
            return array.copy(), np.arange(n, dtype=np.int32)
        ascending = np.argsort(array[::-1], kind="mergesort")
        # NaNs sort at the end of ascending order. Reverse the finite portion
        # and the NaN portion separately so both keep ascending index ties.
        finite = n
        while finite and np.isnan(array[n - 1 - ascending[finite - 1]]):
            finite -= 1
        order = np.empty(n, dtype=np.int32)
        for i in range(finite):
            order[i] = n - 1 - ascending[finite - 1 - i]
        for i in range(finite, n):
            order[i] = n - 1 - ascending[n - 1 - (i - finite)]
        return array[order], order

    values = np.zeros(k, dtype=array.dtype)  # aka scores
    indices = np.zeros(k, dtype=np.int32)
    for i in range(k):
        heap_push(values, indices, array[i], i, i)

    i = k
    # A NaN at the root is displaced by any numeric candidate. Once the
    # root is numeric, it stays numeric for the rest of this selection.
    while i < n and np.isnan(values[0]):
        value = array[i]
        if not np.isnan(value):
            values[0] = value
            indices[0] = i
            sift_up(values, indices, 0, k)
        i += 1
    for i in range(i, n):
        value = array[i]
        if value > values[0]:
            values[0] = value
            indices[0] = i
            sift_up(values, indices, 0, k)

    if sorted:
        ascending = np.argsort(values)
        finite = k
        while finite and np.isnan(values[ascending[finite - 1]]):
            finite -= 1
        order = np.empty(k, dtype=np.int64)
        order[:finite] = ascending[:finite][::-1]
        order[finite:] = ascending[finite:]
        # Continuous scores need only one sort. For actual ties, sort just
        # that group by document index without transforming the scores.
        start = 0
        while start < k:
            end = start + 1
            score = values[order[start]]
            while end < k and (start >= finite or values[order[end]] == score):
                end += 1
            if end - start > 1:
                group = order[start:end]
                order[start:end] = group[np.argsort(indices[group])]
            start = end
        indices = indices[order]
        values = values[order]

    return values, indices


def topk(query_scores, k, backend="numba", sorted=True):
    """Return scores and indices for the top k entries of a 1-D score array.

    Descending order is by score with ascending indices for ties and NaNs last.
    ``sorted=False`` selects the same entries in an unspecified order.
    """
    if backend not in ["numba"]:
        raise ValueError(
            "Invalid backend. Only 'numba' is supported."
        )
    elif backend == "numba":
        if k < 0:
            raise ValueError(f"k must be a non-negative integer, but got {k}.")
        uns_scores, uns_indices = _numba_sorted_top_k(query_scores, k, sorted)
        if sorted:
            # already sorted inside _numba_sorted_top_k
            query_inds = uns_indices
            query_scores = uns_scores
        else:
            query_inds = uns_indices
            query_scores = uns_scores

        return query_scores, query_inds

    else:
        raise ValueError("Invalid backend. Only 'numba' is supported.")
