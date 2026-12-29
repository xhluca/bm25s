import codecs
import io
import json
import locale
import logging
import math
import operator
import os
import stat
import warnings
from contextlib import contextmanager
from itertools import chain, filterfalse, islice
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def _faketqdm(*args, **kwargs):
    return args[0] if len(args) > 0 else None
try:
    if os.environ.get("DISABLE_TQDM", False):
        tqdm = _faketqdm
    else:
        from tqdm.auto import tqdm
except ImportError:
    tqdm = _faketqdm


from . import json_functions

logger = logging.getLogger(__name__)

GH_URL = "https://github.com/xhluca/bm25s/releases/download/data/{}.zip"
BASE_URL = GH_URL


def clean_results_keys(beir_results):
    return {k.split("@")[-1]: v for k, v in beir_results.items()}


def _custom_document_scores(pairs):
    """Keep first keys and their highest scores in a single pass."""
    hits = {}
    buckets = {}
    for doc_id, score in pairs:
        # Updating from a one-item dict lets CPython reuse the ID's hash.
        # The output dict compares keys in the same order as plain insertion.
        item = {doc_id: score}
        size = len(hits)
        hits.update(item)

        # A frozenset of the dict's keys also reuses the stored hash. Keep
        # separate entries for distinct IDs that happen to have the same hash.
        bucket = buckets.setdefault(hash(frozenset(item)), [])
        if len(hits) != size:
            bucket.append(item)
            continue

        index = 0
        if len(bucket) > 1:
            keys = [next(iter(entry)) for entry in bucket]
            index = keys.index(doc_id)
        previous = bucket[index]
        best = next(iter(previous.values()))
        if score > best or math.isnan(best):
            bucket[index] = dict.fromkeys(previous, score)
        else:
            hits.update(previous)
    return hits


def _native_document_scores(doc_ids, scores):
    hits = {}
    for doc_id, score in zip(doc_ids, scores):
        current = hits.setdefault(doc_id, score)
        if current is not score and (score > current or math.isnan(current)):
            hits[doc_id] = score
    return hits


def _best_document_scores(doc_ids, scores):
    # Unbox retrieval rows in bulk. For other inputs only convert paired scores.
    if (
        type(scores) is np.ndarray
        and scores.ndim == 1
        and scores.dtype in (np.float32, np.float64)
    ):
        scores = scores.tolist()
    else:
        scores = map(float, scores)

    if type(doc_ids) is np.ndarray:
        if doc_ids.dtype.kind in "iuUS":
            return _native_document_scores(doc_ids.tolist(), scores)
        if doc_ids.dtype.kind == "O":
            doc_ids = doc_ids.tolist()
    if type(doc_ids) is range:
        return dict(zip(doc_ids, scores))
    if type(doc_ids) not in (list, tuple):
        return _custom_document_scores(zip(doc_ids, scores))
    if not doc_ids:
        return {}

    # Only use repeat lookups for exact built-in types, never subclasses
    # that could provide their own hashing and comparison methods.
    kind = type(doc_ids[0])
    if kind not in (str, int, bytes, float, bool) or (
        list(map(type, doc_ids)).count(kind) != len(doc_ids)
    ):
        scores = list(islice(scores, len(doc_ids)))
        if not all(map(operator.ge, scores, scores[1:])):
            return _custom_document_scores(zip(doc_ids, scores))
        # Ranked rows already have the best hit first.
        hits = {}
        for doc_id, score in zip(doc_ids, scores):
            hits.setdefault(doc_id, score)
        return hits

    # For a single document we only need a maximum over the paired scores.
    if doc_ids[0] == doc_ids[-1] and doc_ids.count(doc_ids[0]) == len(doc_ids):
        paired = islice(scores, len(doc_ids))
        first = next(paired, None)
        if first is None:
            return {}
        numeric = filterfalse(math.isnan, chain((first,), paired))
        return {doc_ids[0]: max(numeric, default=math.nan)}
    return _native_document_scores(doc_ids, scores)


def postprocess_results_for_eval(results, scores, query_ids):
    """Convert retrieval rows to BEIR's mapping of query IDs to document scores.

    Supply query_ids in the same order as results and scores. For each query,
    retain the highest float score per document, ignoring NaN unless every
    score for that document is NaN. IDs must be hashable. Hits are visited in
    input order, comparing the stored key to the incoming ID as a dict does.
    Equal IDs keep the first key and its position, even if a later score wins.
    """
    return {
        qid: _best_document_scores(results[i], scores[i])
        for i, qid in enumerate(query_ids)
    }


def _can_rewind(stream):
    # On Windows a pipe may report seekable() and accept seek(0) without
    # actually replaying any bytes.
    return stream.seekable() and not stat.S_ISFIFO(os.fstat(stream.fileno()).st_mode)


def _open_input(path):
    """Open UTF-8 directly when no locale fallback is needed."""
    encoding = locale.getpreferredencoding(False)
    if codecs.lookup(encoding).name == "utf-8":
        return open(path, encoding="utf-8")
    return _open_input_with_fallback(path, encoding)


@contextmanager
def _open_input_with_fallback(path, encoding):
    """Validate and read the same file, consuming pipes only once."""
    with open(path, "rb") as raw:
        if _can_rewind(raw):
            # Choose one encoding before yielding any records. A UTF-8
            # character can span two chunks, including the final one.
            decoder = codecs.getincrementaldecoder("utf-8")()
            try:
                for chunk in iter(lambda: raw.read(1024 * 1024), b""):
                    decoder.decode(chunk)
                decoder.decode(b"", final=True)
            except UnicodeDecodeError:
                pass  # Keep the legacy encoding for the entire file.
            else:
                encoding = "utf-8"
            raw.seek(0)

        if encoding != "utf-8":
            warnings.warn(
                f"Reading {path} using {encoding} is deprecated. Convert it to UTF-8.",
                DeprecationWarning,
                stacklevel=4,  # Skip this helper, __enter__ and the loader.
            )
        with io.TextIOWrapper(raw, encoding=encoding) as stream:
            yield stream


def merge_cqa_dupstack(data_path, show_progress=True, leave_progress=False):
    """Merge missing CQADupStack outputs as UTF-8, leaving existing files intact.

    On non-UTF-8 systems, non-seekable inputs and files that fail UTF-8
    validation use the locale encoding and warn at the call site. Queries use
    raw UTF-8 with orjson and ASCII escapes with the standard library, which
    preserves escaped lone surrogates.
    """
    data_path = Path(data_path)
    dataset = data_path.name
    assert dataset == "cqadupstack", "Dataset must be CQADupStack"

    # check if corpus.jsonl exists
    corpus_path = data_path / "corpus.jsonl"
    if not corpus_path.exists():
        # combine all the corpus files into one
        # corpus files are located under cqadupstack/<name>/corpus.jsonl
        corpus_files = list(data_path.glob("*/corpus.jsonl"))
        with open(corpus_path, "w", encoding="utf-8") as f:
            for file in tqdm(corpus_files, desc="Merging Corpus", leave=leave_progress, disable=not show_progress):
                # get the name of the corpus
                corpus_name = file.parent.name

                with _open_input(file) as f2:
                    for line in tqdm(
                        f2, desc=f"Merging {corpus_name} Corpus", leave=leave_progress, disable=not show_progress
                    ):
                        line = json_functions.loads(line)
                        # add the corpus name to _id
                        line["_id"] = f"{corpus_name}_{line['_id']}"
                        # write back to file
                        f.write(json.dumps(line)) # json_functions.dumps generates json that can't be read by beir
                        f.write("\n")

    # now, do the same for queries.jsonl
    queries_path = data_path / "queries.jsonl"
    if not queries_path.exists():
        queries_files = list(data_path.glob("*/queries.jsonl"))
        with open(queries_path, "w", encoding="utf-8") as f:
            for file in tqdm(queries_files, desc="Merging Queries", leave=leave_progress, disable=not show_progress):
                # get the name of the corpus
                corpus_name = file.parent.name

                with _open_input(file) as f2:
                    for line in tqdm(
                        f2, desc=f"Merging {corpus_name} Queries", leave=leave_progress, disable=not show_progress
                    ):
                        line = json_functions.loads(line)
                        # add the corpus name to _id
                        line["_id"] = f"{corpus_name}_{line['_id']}"
                        # write back to file
                        if json_functions.ORJSON_AVAILABLE:
                            f.write(json_functions.dumps(line, ensure_ascii=False))
                        else:
                            f.write(json.dumps(line))
                        f.write("\n")

    # now, do the same for qrels/test.tsv
    qrels_path = data_path / "qrels" / "test.tsv"
    qrels_path.parent.mkdir(parents=True, exist_ok=True)

    if not qrels_path.exists():
        qrels_files = list(data_path.glob("*/qrels/test.tsv"))
        with open(qrels_path, "w", encoding="utf-8") as f:
            # First, write the columns: query-id	corpus-id	score
            f.write("query-id\tcorpus-id\tscore\n")
            for file in tqdm(qrels_files, desc="Merging Qrels", leave=leave_progress, disable=not show_progress):
                # get the name of the corpus
                corpus_name = file.parent.parent.name
                with _open_input(file) as f2:
                    # skip first line
                    next(f2)

                    for line in tqdm(
                        f2, desc=f"Merging {corpus_name} Qrels", leave=leave_progress, disable=not show_progress
                    ):
                        # since it's a tsv, split by tab
                        qid, cid, score = line.strip().split("\t")
                        # add the corpus name to _id
                        qid = f"{corpus_name}_{qid}"
                        cid = f"{corpus_name}_{cid}"
                        # write back to file
                        f.write(f"{qid}\t{cid}\t{score}\n")


def download_dataset(
    dataset,
    base_url=GH_URL,
    save_dir="./datasets",
    unzip=True,
    redownload=False,
    show_progress=True,
    leave_progress=False,
):
    import urllib.request
    import urllib.error
    import zipfile
    from pathlib import Path
    from tqdm.auto import tqdm

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    url = base_url.format(dataset)
    # check if zip file already exist
    save_zip_path = save_dir / "archive" / f"{dataset}.zip"
    save_zip_path.parent.mkdir(parents=True, exist_ok=True)

    def download_file(src_url, dst_path, desc):
        pbar = tqdm(
            unit="B",
            unit_scale=True,
            desc=desc,
            leave=leave_progress,
            disable=not show_progress,
        )
        with open(dst_path, "wb") as f:
            response = urllib.request.urlopen(src_url)
            total_size = int(response.headers.get("content-length", 0))
            block_size = 8192 * 2
            pbar.total = total_size
            while True:
                buffer = response.read(block_size)
                if not buffer:
                    break
                f.write(buffer)
                pbar.update(len(buffer))

        pbar.close()

    def download_multipart_release(dataset_url, dst_path):
        part_paths = []
        for part_idx in range(1000):
            part_path = dst_path.parent / f"{dst_path.name}.part-{part_idx:03d}"
            part_url = f"{dataset_url}.part-{part_idx:03d}"
            try:
                download_file(
                    part_url, part_path, f"Downloading {dataset} part {part_idx:03d}"
                )
            except urllib.error.HTTPError as exc:
                if part_path.exists():
                    part_path.unlink()
                if exc.code == 404 and part_idx > 0:
                    break
                raise
            part_paths.append(part_path)

        if not part_paths:
            raise FileNotFoundError(
                f"No release assets found for dataset {dataset} at {dataset_url}"
            )

        with open(dst_path, "wb") as f_out:
            for part_path in tqdm(
                part_paths,
                desc=f"Assembling {dataset}",
                leave=leave_progress,
                disable=not show_progress,
            ):
                with open(part_path, "rb") as f_in:
                    while True:
                        chunk = f_in.read(8192 * 2)
                        if not chunk:
                            break
                        f_out.write(chunk)
                part_path.unlink()

    if not save_zip_path.exists() or redownload:
        try:
            download_file(url, save_zip_path, f"Downloading {dataset}")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                download_multipart_release(url, save_zip_path)
            else:
                raise

    # now that we have the zip file, extract it
    if unzip:
        with zipfile.ZipFile(save_zip_path, "r") as zip_ref:
            zip_ref.extractall(save_dir)

        # if it's CQADupStack, merge the corpus, queries, and qrels
        if dataset == "cqadupstack":
            merge_cqa_dupstack(save_dir / dataset, show_progress=show_progress, leave_progress=leave_progress)

        return save_dir / dataset
    else:
        return save_zip_path


def load_jsonl(
    dataset,
    fname,
    save_dir="./datasets",
    show_progress=True,
    leave_progress=False,
    return_dict=True,
    force_title=False,
    remove=None,
):
    """Read UTF-8 JSONL.

    On non-UTF-8 systems, non-seekable inputs and files that fail UTF-8
    validation use the locale encoding and emit a DeprecationWarning at the
    call site. Seekable files supply a line total even when progress is
    disabled. Pipes are read once without a total.
    """
    dataset_path = Path(save_dir) / dataset
    corpus_path = dataset_path / fname

    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus file not found at {corpus_path}")

    corpus = []
    with _open_input(corpus_path) as f:
        num_lines = None
        if _can_rewind(f):
            num_lines = sum(1 for _ in f.buffer)
            f.seek(0)
        pbar = tqdm(
            f,
            desc="[{}] loading {}".format(dataset, fname),
            leave=leave_progress,
            disable=not show_progress,
            total=num_lines,
        )
        for line in pbar:
            line = json_functions.loads(line)
            if force_title:
                line["title"] = line.get("title")
            if remove is not None:
                for key in remove:
                    del line[key]
            corpus.append(line)
            # update the progress bar wrt the number of bytes read

    if return_dict:
        corpus = {doc.pop("_id"): doc for doc in corpus}

    return corpus


def load_corpus(dataset, save_dir="./datasets", show_progress=True, leave_progress=False, return_dict=True):
    return load_jsonl(
        dataset=dataset,
        save_dir=save_dir,
        show_progress=show_progress,
        leave_progress=leave_progress,
        return_dict=return_dict,
        fname="corpus.jsonl",
        force_title=True,
        remove=["metadata"],
    )


def load_queries(dataset, save_dir="./datasets", show_progress=True, leave_progress=False, return_dict=True):
    return load_jsonl(
        dataset=dataset,
        save_dir=save_dir,
        show_progress=show_progress,
        leave_progress=leave_progress,
        return_dict=return_dict,
        fname="queries.jsonl",
        force_title=False,
        remove=["metadata"],
    )


def load_qrels(
    dataset, split="test", save_dir="./datasets", show_progress=True, leave_progress=False, return_dict=True
):
    """Read UTF-8 qrels TSV.

    On non-UTF-8 systems, non-seekable inputs and files that fail UTF-8
    validation use the locale encoding and emit a DeprecationWarning at the
    call site.
    """
    if split not in ["train", "dev", "test"]:
        raise ValueError("split must be one of ['train', 'dev', 'test']")

    dataset_path = Path(save_dir) / dataset
    qrels_path = dataset_path / "qrels" / f"{split}.tsv"

    if not qrels_path.exists():
        raise FileNotFoundError(f"Qrels file not found at {qrels_path}")

    qrels = []
    with _open_input(qrels_path) as f:
        # skip first line
        next(f)
        for line in tqdm(
            f,
            desc="Loading Qrels {}".format(dataset),
            leave=leave_progress,
            disable=not show_progress,
        ):
            qid, cid, score = line.strip().split("\t")
            qrels.append((qid, cid, int(score)))

    if return_dict:
        qrels_dict = {}
        for qid, cid, score in qrels:
            qrels_dict.setdefault(qid, {})[cid] = score
        qrels = qrels_dict

    return qrels


def evaluate(
    qrels: Dict[str, Dict[str, int]],
    results: Dict[str, Dict[str, float]],
    k_values: List[int],
    ignore_identical_ids: bool = True,
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, float]]:
    """
    Acknowledgement: This function is adapted from BEIR's EvaluateRetrieval class.
    License for this function: Apache-2.0
    """
    try:
        import pytrec_eval
    
    except ImportError:
        raise ImportError(
            "Please install pytrec_eval to use this function. You can install it via `pip install pytrec_eval`."
        )

    if ignore_identical_ids:
        logger.info(
            "For evaluation, we ignore identical query and document ids (default), please explicitly set ``ignore_identical_ids=False`` to ignore this."
        )
        popped = []
        for qid, rels in results.items():
            for pid in list(rels):
                if qid == pid:
                    results[qid].pop(pid)
                    popped.append(pid)

    ndcg = {}
    _map = {}
    recall = {}
    precision = {}

    for k in k_values:
        ndcg[f"NDCG@{k}"] = 0.0
        _map[f"MAP@{k}"] = 0.0
        recall[f"Recall@{k}"] = 0.0
        precision[f"P@{k}"] = 0.0

    map_string = "map_cut." + ",".join([str(k) for k in k_values])
    ndcg_string = "ndcg_cut." + ",".join([str(k) for k in k_values])
    recall_string = "recall." + ",".join([str(k) for k in k_values])
    precision_string = "P." + ",".join([str(k) for k in k_values])
    evaluator = pytrec_eval.RelevanceEvaluator(
        qrels, {map_string, ndcg_string, recall_string, precision_string}
    )
    scores = evaluator.evaluate(results)

    for query_id in scores.keys():
        for k in k_values:
            ndcg[f"NDCG@{k}"] += scores[query_id]["ndcg_cut_" + str(k)]
            _map[f"MAP@{k}"] += scores[query_id]["map_cut_" + str(k)]
            recall[f"Recall@{k}"] += scores[query_id]["recall_" + str(k)]
            precision[f"P@{k}"] += scores[query_id]["P_" + str(k)]

    for k in k_values:
        ndcg[f"NDCG@{k}"] = round(ndcg[f"NDCG@{k}"] / len(scores), 5)
        _map[f"MAP@{k}"] = round(_map[f"MAP@{k}"] / len(scores), 5)
        recall[f"Recall@{k}"] = round(recall[f"Recall@{k}"] / len(scores), 5)
        precision[f"P@{k}"] = round(precision[f"P@{k}"] / len(scores), 5)

    for eval in [ndcg, _map, recall, precision]:
        logger.info("\n")
        for k in eval.keys():
            logger.info("{}: {:.4f}".format(k, eval[k]))

    return ndcg, _map, recall, precision
