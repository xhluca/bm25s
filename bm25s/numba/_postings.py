"""Bounded retrieval paths for single-threaded float32 queries."""

import numpy as np
from numba import njit

from .selection import _numba_sorted_top_k, heap_push, sift_up


def _compile_postings(func):
    """Reuse compiled kernels across processes when Numba can cache them."""
    try:
        return njit(nogil=True, cache=True)(func)
    except RuntimeError as exc:
        # A read-only install with no writable user cache must still import.
        if "no locator available" not in str(exc):
            raise
        return njit(nogil=True)(func)


def _try_postings(flat, pointers, k, sorted, data, indptr, indices, num_docs):
    if num_docs >= 2**31 or not 0 < k <= 1024 or len(flat) > 65_536:
        return None
    # Numba does not bounds-check posting offsets. Validate before the first lookup.
    if flat.size and (flat.min() < 0 or flat.max() >= len(indptr) - 1):
        raise ValueError("The query contains a token ID outside the index.")
    result = _sparse_batch(flat, pointers, k, sorted, data, indptr, indices, num_docs)
    # Prefer the original dense scan when the float32 score vector fits in 512 KiB.
    if result is not None or num_docs <= 131_072:
        return result

    # Share high-frequency term columns. Other terms advance their own cursors.
    starts = indptr[flat]
    ends = indptr[flat + 1]
    distinct, token_map, counts = np.unique(flat, return_inverse=True, return_counts=True)
    hits = indptr[distinct + 1] - indptr[distinct]
    chosen = np.flatnonzero((counts > 1) & (hits >= num_docs // 16))
    # Bound the shared scratch buffer to 64 x 2048 float32 values (512 KiB).
    if len(chosen) > 64:
        savings = (counts - 1) * hits
        chosen = chosen[np.argsort(savings[chosen])[-64:]]
    slots = np.full(len(distinct), -1, dtype=np.int32)
    slots[chosen] = np.arange(len(chosen), dtype=np.int32)
    cached = distinct[chosen]
    return _shared_batch(
        indptr[cached],
        indptr[cached + 1],
        slots[token_map],
        starts,
        ends,
        pointers,
        k,
        sorted,
        data,
        indices,
        num_docs,
        2048,
    )


@_compile_postings
def _shared_batch(begin, end, tokens, starts, ends, pointers, k, sorted, data, indices, n, width):
    """Score one tile at a time and keep the same document order as the full scan."""
    queries = len(pointers) - 1
    values = np.empty((queries, k), dtype=np.float32)
    docs = np.empty((queries, k), dtype=np.int32)
    columns = np.empty((len(begin), width), dtype=np.float32)
    scores = np.empty(width, dtype=np.float32)

    for base in range(0, n, width):
        until = min(n, base + width)
        count = until - base
        for col in range(len(begin)):
            columns[col, :count] = 0
            pos = begin[col]
            last = base - 1
            while pos < end[col]:
                doc = indices[pos]
                if doc >= until:
                    break
                if doc <= last:
                    return None
                columns[col, doc - base] = data[pos]
                last = doc
                pos += 1
            begin[col] = pos

        for i in range(queries):
            scores[:count] = 0
            for j in range(pointers[i], pointers[i + 1]):
                col = tokens[j]
                if col >= 0:
                    for offset in range(count):
                        scores[offset] += columns[col, offset]
                else:
                    pos = starts[j]
                    while pos < ends[j] and indices[pos] < until:
                        if indices[pos] < base:
                            return None
                        scores[indices[pos] - base] += data[pos]
                        pos += 1
                    starts[j] = pos
            val = values[i]
            idx = docs[i]
            initial = min(k, count) if base == 0 else 0
            for offset in range(initial):
                heap_push(val, idx, scores[offset], offset, offset)
            if base:
                # Checking the tile first lets LLVM vectorize the rejection pass.
                threshold = val[0]
                better = False
                for offset in range(count):
                    better |= scores[offset] > threshold
                if not better:
                    continue
            for offset in range(initial, count):
                if scores[offset] > val[0]:
                    val[0] = scores[offset]
                    idx[0] = base + offset
                    sift_up(val, idx, 0, k)
    for col in range(len(begin)):
        if begin[col] != end[col]:
            return None
    for j in range(len(tokens)):
        if tokens[j] < 0 and starts[j] != ends[j]:
            return None
    if sorted:
        for i in range(queries):
            order = np.flip(np.argsort(values[i]))
            values[i] = values[i][order]
            docs[i] = docs[i][order]
    return values, docs


@_compile_postings
def _sparse_batch(flat, pointers, k, sorted, data, indptr, indices, n):
    """Merge postings in document and query order before calling the usual top-k selector."""
    # A compact row needs at most one entry per hit plus the first k documents.
    # Limit it to a fraction of the dense scan, capped at 8 MiB of scores and IDs.
    rows = len(pointers) - 1
    hits = 0
    widest = 0
    for r in range(rows):
        width = pointers[r + 1] - pointers[r]
        total = 0
        for j in range(pointers[r], pointers[r + 1]):
            term = flat[j]
            total += indptr[term + 1] - indptr[term]
        if total > min(n // 12, 1 << 20):
            return None
        hits = max(hits, total)
        widest = max(widest, width)

    values = np.empty((rows, k), dtype=np.float32)
    ids = np.empty((rows, k), dtype=np.int32)
    compact = np.empty(hits + k, dtype=np.float32)
    documents = np.empty(hits + k, dtype=np.int32)
    tree = np.empty(max(2, 2 * widest), dtype=np.int64)
    cursor = np.empty(widest, dtype=np.int64)
    limit = np.empty(widest, dtype=np.int64)
    sentinel = np.int64(n) << 32

    for r in range(rows):
        first = pointers[r]
        width = pointers[r + 1] - first
        for j in range(k):
            compact[j] = 0
            documents[j] = j

        # Each leaf holds the next (document, query position) for one posting
        # list. The root is the minimum. Breaking ties by query position keeps
        # float32 addition in the original order, even for repeated terms.
        tree[1] = sentinel
        for t in range(width):
            term = flat[first + t]
            cursor[t] = indptr[term]
            limit[t] = indptr[term + 1]
            tree[width + t] = sentinel
            if cursor[t] < limit[t]:
                doc = np.int64(indices[cursor[t]])
                if doc < 0 or doc >= n:
                    return None
                tree[width + t] = (doc << 32) | t
        for node in range(width - 1, 0, -1):
            tree[node] = min(tree[2 * node], tree[2 * node + 1])

        length = k
        while tree[1] < sentinel:
            doc = tree[1] >> 32
            score = np.float32(0)
            while tree[1] >> 32 == doc:
                slot = tree[1] & 0xFFFFFFFF
                pos = cursor[slot]
                score += data[pos]
                pos += 1
                cursor[slot] = pos
                node = width + slot
                tree[node] = sentinel
                if pos < limit[slot]:
                    following = np.int64(indices[pos])
                    if following <= doc or following >= n:
                        return None
                    tree[node] = (following << 32) | slot
                while node > 1:
                    node >>= 1
                    tree[node] = min(tree[2 * node], tree[2 * node + 1])

            # After the first k documents, an untouched zero cannot enter a nonnegative heap.
            if score < 0:
                return None
            if doc < k:
                compact[doc] = score
            else:
                compact[length] = score
                documents[length] = doc
                length += 1

        scores, order = _numba_sorted_top_k(compact[:length], k=k, sorted=sorted)
        values[r] = scores
        for j in range(k):
            ids[r, j] = documents[order[j]]
    return values, ids
