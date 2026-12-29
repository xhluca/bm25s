import logging
import mmap
import os
from inspect import getattr_static
from types import GetSetDescriptorType, MemberDescriptorType, WrapperDescriptorType

import numpy as np

logger = logging.getLogger(__name__)

try:
    import orjson as json
except ImportError:
    import json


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


def _is_plain_record(value, base=object):
    """Exclude classes before static lookup can touch a metaclass's __dict__."""
    kind = type(value)
    if type(kind) is not type or issubclass(kind, (type, int, float, complex, str, bytes)):
        return False
    # getattr_static cannot see instance hooks behind a shadowed __dict__.
    storage = getattr_static(kind, "__dict__")
    if not (type(storage) is GetSetDescriptorType or type(storage) is MemberDescriptorType):
        return False
    if storage.__name__ != "__dict__":
        return False
    owner = storage.__objclass__
    if owner is not type and not any(owner is base for base in kind.__mro__):
        return False
    if type(getattr_static(value, "__getattribute__")) is not WrapperDescriptorType:
        return False
    if base is not object and any(
        getattr_static(kind, name, None) is not getattr_static(base, name)
        for name in ("__iter__", "__len__")
    ):
        return False
    return all(
        getattr_static(value, name, None) is getattr_static(base, name, None)
        for name in (
            "__array__", "__array_interface__", "__array_struct__",
            "__getattr__", "__getitem__",
        )
    )


def _is_ragged_corpus_error(error, results):
    """Recognize NumPy shape errors without retrying any conversion hooks."""
    # A Python hook may raise the same error and even mutate its container.
    if type(error) is not ValueError or error.__traceback__.tb_next is not None:
        return False
    if not str(error).startswith("setting an array element with a sequence."):
        return False

    # Native hooks may leave no Python frame. Traverse sequences using the
    # built-in iterator so we never retry an application's conversion code.
    plain = (
        str, bytes, int, float, complex, bool, dict, type(None), object,
        range, bytearray, memoryview, set, frozenset,
        np.ndarray, *np.sctypeDict.values(),
    )
    seen = set()
    pending = [results]
    while pending:
        for value in pending.pop():
            kind = type(value)
            if issubclass(kind, (list, tuple)):
                base = list if issubclass(kind, list) else tuple
                if kind is not base and not _is_plain_record(value, base):
                    return False
                if id(value) not in seen:
                    seen.add(id(value))
                    pending.append(base.__iter__(value))
            elif not any(kind is t for t in plain) and not _is_plain_record(value):
                return False
    return True


def _reshape_corpus_results(results, shape):
    """Reshape matches without splitting a document across result cells.

    Keep NumPy's inferred dtype for a one-dimensional result. Store each
    original entry in one object-array cell if NumPy adds extra axes or
    encounters ragged plain data. This includes list and tuple subclasses
    that inherit the built-in sequence behavior without conversion hooks.
    Propagate conversion errors even in nested entries.
    """
    try:
        array = np.array(results)
    except ValueError as error:
        if not _is_ragged_corpus_error(error, results):
            raise
        array = None

    if array is None or array.ndim != 1:
        array = np.empty(len(results), dtype=object)
        for i, result in enumerate(results):
            array[i] = result

    return array.reshape(shape)


def change_extension(path, new_extension):
    """Replace the final filename extension, or append one if it has none."""
    path = str(path)
    return os.path.splitext(path)[0] + new_extension


def find_newline_positions(path, show_progress=True, leave_progress=True, encoding="utf-8"):
    path = str(path)
    indexes = []
    with open(path, "r", encoding=encoding) as f:
        indexes.append(f.tell())
        pbar = tqdm(
            total=os.path.getsize(path),
            desc="Finding newlines for mmindex",
            unit="B",
            unit_scale=True,
            disable=not show_progress,
            leave=leave_progress,
        )

        while f.readline():
            t = f.tell()
            indexes.append(t)
        
            if pbar is not None:
                pbar.update(t - indexes[-2])
        
        if pbar is not None:
            pbar.close()

    return indexes[:-1]


def save_mmindex(indexes, path, encoding="utf-8"):
    path = str(path)
    index_file = change_extension(path, ".mmindex.json")
    with open(index_file, "w", encoding=encoding) as f:
        f.write(json_functions.dumps(indexes))


def load_mmindex(path, encoding="utf-8"):
    path = str(path)
    index_file = change_extension(path, ".mmindex.json")
    with open(index_file, "r", encoding=encoding) as f:
        return json_functions.loads(f.read())


# now we can jump to any line in the file thanks to the index and mmap
def get_line(
    path,
    index,
    mmindex,
    encoding="utf-8",
    file_obj=None,
    mmap_obj=None,
) -> str:
    path = str(path)
    if file_obj is None:
        file_obj = open(path, "r", encoding=encoding)
        CLOSE_FILE = True
    else:
        CLOSE_FILE = False

    if mmap_obj is None:
        mmap_obj = mmap.mmap(file_obj.fileno(), 0, access=mmap.ACCESS_READ)
        CLOSE_MMAP = True
    else:
        CLOSE_MMAP = False

    mmap_obj.seek(mmindex[index])
    result = mmap_obj.readline().decode(encoding)

    if CLOSE_MMAP:
        mmap_obj.close()

    if CLOSE_FILE:
        file_obj.close()

    return result


class JsonlCorpus:
    """
    A class to read a jsonl file line by line using mmap, allowing extremely fast
    access to any line in the file. For example, you could access the N-th line
    of a 10GB file in a fraction of a second, returning a dictionary.

    Example
    --------

    Traditioanally, you would read a jsonl file line by line like this:

    ```python
    import json
    data = [json.loads(line) for line in open("file.jsonl")]
    print(corpus[1000])
    ```

    This is memory inefficient and has a large overhead. Instead, you can use this class:

    ```python
    corpus = JsonlCorpus("file.jsonl")
    print(corpus[1000])
    ```

    Which only loads the line you need into memory, and is much faster.
    """

    def __init__(self, path, show_progress=True, leave_progress=True, save_index=True, verbosity=1, encoding='utf-8'):
        self.path = path
        self.verbosity = verbosity
        self.encoding = encoding

        # if the index file does not exist, create it
        if os.path.exists(change_extension(path, ".mmindex.json")):
            self.mmindex = load_mmindex(path, encoding=self.encoding)
        else:
            logger.info("Creating index file for jsonl corpus")
            mmindex = find_newline_positions(
                path, show_progress=show_progress, leave_progress=leave_progress, encoding=self.encoding
            )
            if save_index:
                save_mmindex(mmindex, path, encoding=self.encoding)

            self.mmindex = mmindex

        # Finally, open the file and mmap objects
        self.load()

    def __len__(self):
        return len(self.mmindex)

    def __getitem__(self, index):
        """Read one record or a selection of records.

        An ndarray of indices returns an array with the same shape. Each
        cell holds one decoded record, even when that record is a list.
        """
        # An empty corpus has no lines: integer indexing is out of range, mirroring a
        # regular empty list. Slice/list/ndarray indexing return an empty result.
        if len(self.mmindex) == 0 and isinstance(index, int):
            raise IndexError("index out of range for empty JsonlCorpus")

        # handle multiple indices
        if isinstance(index, int):
            return json_functions.loads(
                get_line(
                    self.path,
                    index,
                    self.mmindex,
                    encoding=self.encoding,
                    file_obj=self.file_obj,
                    mmap_obj=self.mmap_obj,
                )
            )

        if isinstance(index, slice):
            return [self.__getitem__(i) for i in range(*index.indices(len(self)))]
        if isinstance(index, (list, tuple)):
            return [self.__getitem__(i) for i in index]
        if isinstance(index, np.ndarray):
            # if it's an ndarray, this means each element is an index, and the array can
            # be of any shape. thus, we should flatten it first, get the results as if it
            # was a list, and then reshape it back to the original shape
            index_flat = index.flatten().tolist()
            results = [self.__getitem__(i) for i in index_flat]
            reshaped = _reshape_corpus_results(results, index.shape)
            return reshaped
        
        raise TypeError("Invalid index type")

    def close(self):
        """
        Close the file and mmap objects. This is useful if you want to free up memory. To reopen them, use the `load` method.
        If you don't call this method, the objects will be closed automatically when the object is deleted.
        """
        if hasattr(self, "file_obj") and self.file_obj is not None:
            self.file_obj.close()
            # delete the object
            del self.file_obj
            self.file_obj = None
        if hasattr(self, "mmap_obj") and self.mmap_obj is not None:
            self.mmap_obj.close()
            # delete the object
            del self.mmap_obj
            self.mmap_obj = None
        if self.verbosity >= 1:
            logger.info("Closed file and mmap objects")
    
    def load(self):
        """
        Load the file and mmap objects. This is useful if you closed them and want to reopen them.

        Note
        ----
        This is called automatically when the object is created. You don't need to call it manually.
        Also, if there is an existing file and mmap object, this will close them before reopening.
        """
        self.close()  # close any existing file and mmap objects

        self.file_obj = open(self.path, "r", encoding=self.encoding)
        # mmap cannot map a zero-length file (ValueError: cannot mmap an empty file).
        # A zero-byte .jsonl is valid only when its line index is empty too. A
        # nonempty saved/in-memory index means the corpus was truncated after
        # indexing; accepting it would report a stale nonzero length and fail
        # only later on item access. Preserve the existing fail-fast behavior.
        if os.fstat(self.file_obj.fileno()).st_size == 0:
            if len(self.mmindex) != 0:
                self.file_obj.close()
                self.file_obj = None
                raise ValueError("empty corpus file has a nonempty line index")
            self.mmap_obj = None
        else:
            self.mmap_obj = mmap.mmap(self.file_obj.fileno(), 0, access=mmap.ACCESS_READ)
        if self.verbosity >= 1:
            logger.info("Opened file and mmap objects")
    
    def __del__(self):
        self.close()
