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


@njit(nogil=True)
def _worse(value, index, other_value, other_index):
    if np.isnan(value):
        return not np.isnan(other_value) or index > other_index
    if np.isnan(other_value):
        return False
    return value < other_value or (value == other_value and index > other_index)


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

    # Sorting the whole array avoids quadratic work when all results are requested.
    if k == n and sorted:
        order = np.argsort(-array, kind="mergesort")
        return array[order], order.astype(np.int32)

    values = np.zeros(k, dtype=array.dtype)  # aka scores
    indices = np.zeros(k, dtype=np.int32)
    length = 0

    for i, value in enumerate(array):
        if length < k:
            heap_push(values, indices, value, i, length)
            length += 1
        else:
            if _worse(values[0], indices[0], value, i):
                values[0] = value
                indices[0] = i
                sift_up(values, indices, 0, length)

    if sorted:
        # Stable score sorting after ordering indices resolves equal scores by index.
        by_index = np.argsort(indices)
        order = by_index[np.argsort(-values[by_index], kind="mergesort")]
        indices = indices[order]
        values = values[order]

    return values, indices


def topk(query_scores, k, backend="numba", sorted=True):
    """
    This function is used to retrieve the top-k results for a single query. It will only work
    on a 1-dimensional array of scores.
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
