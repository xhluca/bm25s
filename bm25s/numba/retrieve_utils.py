import os
from numba import njit, prange
import numpy as np
from typing import List, Tuple, Any
import logging

from .. import utils
from ..scoring import _compute_relevance_from_scores_jit_ready
from .selection import _numba_sorted_top_k
from ._postings import _try_postings

logger = logging.getLogger(__name__)

_compute_relevance_from_scores_jit_ready = njit()(_compute_relevance_from_scores_jit_ready)

def _retrieve_internal_jitted(
    query_tokens_ids_flat: np.ndarray,
    query_pointers: np.ndarray,
    k: int,
    sorted: bool,
    dtype: np.dtype,
    int_dtype: np.dtype,
    data: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    num_docs: int,
    nonoccurrence_array: np.ndarray = None,
    weight_mask: np.ndarray = None,
):
    N = len(query_pointers) - 1

    topk_scores = np.zeros((N, k), dtype=dtype)
    topk_indices = np.zeros((N, k), dtype=int_dtype)

    for i in prange(N):
        query_tokens_single = query_tokens_ids_flat[query_pointers[i] : query_pointers[i + 1]]

        # query_tokens_single = np.asarray(query_tokens_single, dtype=int_dtype)
        scores_single = _compute_relevance_from_scores_jit_ready(
            query_tokens_ids=query_tokens_single,
            data=data,
            indptr=indptr,
            indices=indices,
            num_docs=num_docs,
            dtype=dtype,
        )

        # if there's a non-occurrence array, we need to add the non-occurrence score
        # back to the scores
        if nonoccurrence_array is not None:
            nonoccurrence_scores = nonoccurrence_array[query_tokens_single].sum()
            scores_single += nonoccurrence_scores

        if weight_mask is not None:
            scores_single = scores_single * weight_mask

        topk_scores_sing, topk_indices_sing = _numba_sorted_top_k(
            scores_single, k=k, sorted=sorted
        )
        topk_scores[i] = topk_scores_sing
        topk_indices[i] = topk_indices_sing

    return topk_scores, topk_indices


_retrieve_internal_jitted_parallel = njit(parallel=True)(_retrieve_internal_jitted)
_retrieve_internal_jitted_serial = njit(nogil=True)(_retrieve_internal_jitted)


def _retrieve_serial(**kwargs):
    """Try bounded posting lists before falling back to the full serial scan.

    Requires float32 scores, int32 IDs, 32,768 to 2**31 - 1 documents,
    1 <= k <= 1,024, at most 65,536 query IDs, and no weight mask or
    non-occurrence adjustment. If sparse scoring declines a batch, indexes
    above 131,072 documents can use 2,048-document tiles. If neither kernel
    applies, use the original scan. Numba compiles the posting kernels
    without caching when it cannot locate a writable cache.
    """
    if (
        kwargs["num_docs"] >= 32_768
        and kwargs["nonoccurrence_array"] is None
        and kwargs["weight_mask"] is None
        and kwargs["dtype"] == np.float32
        and kwargs["int_dtype"] == np.int32
        and kwargs["data"].dtype == np.float32
    ):
        result = _try_postings(
            kwargs["query_tokens_ids_flat"],
            kwargs["query_pointers"],
            kwargs["k"],
            kwargs["sorted"],
            kwargs["data"],
            kwargs["indptr"],
            kwargs["indices"],
            kwargs["num_docs"],
        )
        if result is not None:
            return result
    return _retrieve_internal_jitted_serial(**kwargs)


def _retrieve_numba_functional(
    query_tokens_ids,
    scores,
    corpus: List[Any] = None,
    k: int = 10,
    sorted: bool = True,
    return_as: str = "tuple",
    show_progress: bool = True,
    leave_progress: bool = False,
    n_threads: int = 0,
    chunksize: int = None,
    nonoccurrence_array=None,
    backend_selection="numba",
    dtype="float32",
    int_dtype="int32",
    weight_mask=None,
):
    from numba import get_num_threads, set_num_threads


    if backend_selection != "numba":
        error_msg = "The `numba` backend must be selected when retrieving using the numba backend. Please choose a different backend or change the backend_selection parameter to numba."
        raise ValueError(error_msg)

    if chunksize != None:
        # warn the user that the chunksize parameter is ignored
        logger.warning(
            "The `chunksize` parameter is ignored in the `retrieve` function when using the `numba` backend."
            "The function will automatically determine the best chunksize."
        )

    allowed_return_as = ["tuple", "documents"]

    if return_as not in allowed_return_as:
        raise ValueError("`return_as` must be either 'tuple' or 'documents'")
    else:
        pass

    if n_threads == -1:
        n_threads = os.cpu_count()
    elif n_threads == 0:
        n_threads = 1

    og_n_threads: int | None = None
    # Use serial execution when n_threads is one, so we don't need to call into numba.
    # This also makes n_threads = 1 thread-safe.
    if n_threads > 1:
        # get og thread count
        og_n_threads = get_num_threads()
        set_num_threads(n_threads)

    # use serial execution when n_threads is one, since we didn't set set_num_threads.
    retrieve_internal = _retrieve_serial if n_threads == 1 else _retrieve_internal_jitted_parallel

    # convert query_tokens_ids from list of list to a flat 1-d np.ndarray with
    # pointers to the start of each query to be used to find the boundaries of each query
    query_pointers = np.cumsum([0] + [len(q) for q in query_tokens_ids], dtype=int_dtype)
    query_tokens_ids_flat = np.concatenate(query_tokens_ids).astype(int_dtype)

    retrieved_scores, retrieved_indices = retrieve_internal(
        query_pointers=query_pointers,
        query_tokens_ids_flat=query_tokens_ids_flat,
        k=k,
        sorted=sorted,
        dtype=np.dtype(dtype),
        int_dtype=np.dtype(int_dtype),
        data=scores["data"],
        indptr=scores["indptr"],
        indices=scores["indices"],
        num_docs=scores["num_docs"],
        nonoccurrence_array=nonoccurrence_array,
        weight_mask=weight_mask,
    )

    # reset the number of threads
    if og_n_threads is not None:
        set_num_threads(og_n_threads)

    if corpus is None:
        retrieved_docs = retrieved_indices
    else:
        # if it is a JsonlCorpus object, we do not need to convert it to a list
        if isinstance(corpus, utils.corpus.JsonlCorpus):
            retrieved_docs = corpus[retrieved_indices]
        elif isinstance(corpus, np.ndarray) and corpus.ndim == 1:
            retrieved_docs = corpus[retrieved_indices]
        else:
            index_flat = retrieved_indices.flatten().tolist()
            results = [corpus[i] for i in index_flat]
            retrieved_docs = np.array(results).reshape(retrieved_indices.shape)

    if return_as == "tuple":
        return retrieved_docs, retrieved_scores
    elif return_as == "documents":
        return retrieved_docs
    else:
        raise ValueError("`return_as` must be either 'tuple' or 'documents'")
