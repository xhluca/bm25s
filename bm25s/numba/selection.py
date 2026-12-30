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
def _ranks_lower(value_a, index_a, value_b, index_b):
    # The heap root is the entry that would be evicted first: the lowest score, and among
    # tied scores the highest index, so that ties are broken by ascending index
    return value_a < value_b or (value_a == value_b and index_a > index_b)


@njit(nogil=True)
def sift_up(values, indices, pos, length):
    # Move the entry at pos towards the leaves until no child ranks lower
    new_value = values[pos]
    new_index = indices[pos]
    childpos = 2 * pos + 1
    while childpos < length:
        rightpos = childpos + 1
        if rightpos < length and _ranks_lower(
            values[rightpos], indices[rightpos], values[childpos], indices[childpos]
        ):
            childpos = rightpos
        if not _ranks_lower(values[childpos], indices[childpos], new_value, new_index):
            break
        values[pos] = values[childpos]
        indices[pos] = indices[childpos]
        pos = childpos
        childpos = 2 * pos + 1
    values[pos] = new_value
    indices[pos] = new_index


@njit(nogil=True)
def heap_pop(values, indices, length):
    return_value = values[0]
    return_index = indices[0]
    values[0] = values[length - 1]
    indices[0] = indices[length - 1]
    sift_up(values, indices, 0, length - 1)
    return return_value, return_index


@njit(nogil=True)
def _numba_sorted_top_k(array: np.ndarray, k: int, sorted=True):
    n = len(array)
    if k > n:
        k = n

    # Turn the first k scores into a heap
    values = array[:k].copy()  # aka scores
    indices = np.arange(k).astype(np.int32)
    for pos in range(k // 2 - 1, -1, -1):
        sift_up(values, indices, pos, k)

    if k > 0:
        for i in range(k, n):
            if array[i] > values[0]:
                values[0] = array[i]
                indices[0] = i
                sift_up(values, indices, 0, k)

    if sorted:
        # The heap returns the lowest ranked entry first, so fill the arrays from the end
        for length in range(k, 1, -1):
            values[length - 1], indices[length - 1] = heap_pop(values, indices, length)

    return values, indices


def topk(query_scores, k, backend="numba", sorted=True):
    """
    This function is used to retrieve the top-k results for a single query. It will only work
    on a 1-dimensional array of scores.

    The results are ordered by descending score, then by ascending index.
    """
    if backend not in ["numba"]:
        raise ValueError(
            "Invalid backend. Only 'numba' is supported."
        )
    elif backend == "numba":
        if k < 0:
            raise ValueError(f"k must be a non-negative integer, but got {k}.")
        # The scores are already sorted, and ties are ordered by ascending index
        query_scores, query_inds = _numba_sorted_top_k(query_scores, k)

        return query_scores, query_inds

    else:
        raise ValueError("Invalid backend. Only 'numba' is supported.")
