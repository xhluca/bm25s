import logging
import mmap
import os
import stat
import tempfile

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


def _lock_shared_index(file, *, writing):
    """Coordinate hard-link readers and writers until their file handle closes."""
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(file.fileno(), msvcrt.LK_LOCK if writing else msvcrt.LK_RLCK, 1)
    else:
        import fcntl

        fcntl.flock(file, fcntl.LOCK_EX if writing else fcntl.LOCK_SH)


def _replace_mmindex(indexes, path, encoding):
    """Refresh the index without replacing a link or detaching its other names."""
    index_file = change_extension(path, ".mmindex.json")
    payload = json_functions.dumps(indexes).encode(encoding)
    try:
        current = open(index_file, "r+b")
    except FileNotFoundError:
        mode = None
    else:
        with current:
            info = os.fstat(current.fileno())
            if info.st_nlink > 1:
                # Replacing one hard link would strand the others on the empty index.
                _lock_shared_index(current, writing=True)
                previous = current.read()
                current.seek(0)
                try:
                    current.write(payload)
                    current.truncate()
                    current.flush()
                except OSError:
                    current.seek(0)
                    current.write(previous)
                    current.truncate()
                    current.flush()
                    raise
                return
            mode = stat.S_IMODE(info.st_mode)

    target = os.path.realpath(index_file)
    try:
        # A new file inside a private directory honors the same umask as save_mmindex.
        with tempfile.TemporaryDirectory(dir=os.path.dirname(target)) as directory:
            tmp = os.path.join(directory, "index")
            with open(tmp, "xb") as output:
                output.write(payload)
            if mode is not None:
                os.chmod(tmp, mode)
            os.replace(tmp, target)
    except OSError as exc:
        if exc.filename is not None:
            exc.filename = index_file
        raise


def load_mmindex(path, encoding="utf-8"):
    path = str(path)
    index_file = change_extension(path, ".mmindex.json")
    with open(index_file, "r", encoding=encoding) as f:
        if os.fstat(f.fileno()).st_nlink > 1:
            _lock_shared_index(f, writing=False)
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
        self.save_index = save_index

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
        If the line index is empty but the corpus now contains records, reopening rebuilds
        the index. With save_index=True (the default), this also writes the updated index
        to disk. Set save_index=False for a memory-only rebuild, which is also
        the default for older objects without this attribute. Regular indexes
        and symlink targets are replaced atomically. Hard links are updated
        in place under a file lock. After a failed refresh, fix the cause and
        call load() again to retry.
        """
        self.close()  # close any existing file and mmap objects

        self.file_obj = open(self.path, "r", encoding=self.encoding)
        try:
            if os.fstat(self.file_obj.fileno()).st_size == 0:
                # A nonempty index means the file was truncated after indexing.
                if len(self.mmindex) != 0:
                    raise ValueError("empty corpus file has a nonempty line index")
                self.mmap_obj = None
            else:
                self.mmap_obj = mmap.mmap(self.file_obj.fileno(), 0, access=mmap.ACCESS_READ)
                if isinstance(self.mmindex, list) and not self.mmindex:
                    offsets = find_newline_positions(
                        self.path, show_progress=False, encoding=self.encoding
                    )
                    # Objects saved before save_index was introduced stay memory-only.
                    if getattr(self, "save_index", False):
                        _replace_mmindex(offsets, self.path, self.encoding)
                    self.mmindex = offsets
        except BaseException:
            self.close()
            raise
        if self.verbosity >= 1:
            logger.info("Opened file and mmap objects")
    
    def __del__(self):
        self.close()
