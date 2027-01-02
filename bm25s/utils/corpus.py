import logging
import mmap
import os
from operator import index as integer_index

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


def _read_mapped_line(mmap_obj, start):
    if type(start) is not int:
        start = integer_index(start)
    # mmap.find performs the same native offset conversion as seek.
    newline = mmap_obj.find(b"\n", start)
    if start < 0 or (newline == -1 and start > len(mmap_obj)):
        raise ValueError("seek out of range")
    return mmap_obj[start : None if newline == -1 else newline + 1]


# now we can jump to any line in the file thanks to the index and mmap
def get_line(
    path,
    index,
    mmindex,
    encoding="utf-8",
    file_obj=None,
    mmap_obj=None,
) -> str:
    """Read the line at an absolute byte offset without moving a shared cursor.

    Offsets must support the integer index protocol. A representable offset
    outside the mapping raises ValueError, and an oversized integer raises
    OverflowError. Keep supplied mappings open until readers finish. Without
    a supplied mapping, this helper seeks on a private mapping.
    """
    if mmap_obj is not None:
        return _read_mapped_line(mmap_obj, mmindex[index]).decode(encoding)
    path = str(path)
    if file_obj is None:
        file_obj = open(path, "r", encoding=encoding)
        CLOSE_FILE = True
    else:
        CLOSE_FILE = False

    try:
        with mmap.mmap(file_obj.fileno(), 0, access=mmap.ACCESS_READ) as mapping:
            mapping.seek(mmindex[index])
            return mapping.readline().decode(encoding)
    finally:
        if CLOSE_FILE:
            file_obj.close()


class JsonlCorpus:
    """
    A class to read a jsonl file line by line using mmap, allowing extremely fast
    access to any line in the file. For example, you could access the N-th line
    of a 10GB file in a fraction of a second, returning a dictionary.

    A loaded corpus can be read concurrently. Finish pending reads before
    loading or closing it. Its line index contains byte offsets in the
    corresponding JSONL file. See get_line for the offset error rules.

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
        if isinstance(index, int):
            mmap_obj = self.mmap_obj
            if mmap_obj is not None:
                line = _read_mapped_line(mmap_obj, self.mmindex[index])
                return json_functions.loads(line.decode(self.encoding))
            if not self.mmindex:
                raise IndexError("index out of range for empty JsonlCorpus")
            return json_functions.loads(
                get_line(self.path, index, self.mmindex, encoding=self.encoding)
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
            reshaped = np.array(results).reshape(index.shape)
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
