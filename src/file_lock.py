"""Small cross-process exclusive file lock (Windows + POSIX).

Used to serialize Chroma writes across uvicorn workers.  Reads stay lock-free;
only the read-modify-write sequences (dedupe → assign ids → add → bump the
change counter) take the lock.  Embedding can be slow, so callers should do
expensive preparation before entering where possible.

The lock file is never deleted: deleting it would introduce a TOCTOU race
where two processes lock different inodes at the same path.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path

_POLL_SECONDS = 0.05


class FileLockTimeout(TimeoutError):
    pass


@contextmanager
def file_lock(path: str | Path, *, timeout: float = 300.0):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o644)
    deadline = time.monotonic() + timeout
    try:
        _acquire(fd, deadline)
        try:
            yield
        finally:
            _release(fd)
    finally:
        os.close(fd)


def _acquire(fd: int, deadline: float) -> None:
    while True:
        try:
            if os.name == "nt":
                import msvcrt

                # msvcrt locks a byte range; make sure the file has one byte.
                if os.fstat(fd).st_size == 0:
                    os.write(fd, b"0")
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except OSError:
            if time.monotonic() >= deadline:
                raise FileLockTimeout(f"could not lock {fd} within timeout")
            time.sleep(_POLL_SECONDS)


def _release(fd: int) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        # Process exit releases the OS lock anyway.
        pass
