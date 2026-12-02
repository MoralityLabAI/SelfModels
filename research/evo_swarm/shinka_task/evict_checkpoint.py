"""Discard staged Linux file-cache pages and verify residency before launching the capped trial."""
import ctypes
import json
import mmap
import os
import sys
from pathlib import Path


def evict(path):
    page = os.sysconf("SC_PAGE_SIZE")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
    with path.open("rb+") as source:
        os.fsync(source.fileno())
        os.posix_fadvise(source.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        with mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_COPY) as mapping:
            pages = (len(mapping) + page - 1) // page
            residency = (ctypes.c_ubyte * pages)()
            address = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
            if libc.mincore(address, len(mapping), residency) != 0:
                raise OSError(ctypes.get_errno(), "mincore")
            resident = sum(x & 1 for x in residency)
    return {"file_bytes": path.stat().st_size, "page_bytes": page, "resident_pages": resident,
            "total_pages": pages}


if __name__ == "__main__":
    result = evict(Path(sys.argv[1]))
    print(json.dumps(result))
    sys.exit(result["resident_pages"] != 0)
