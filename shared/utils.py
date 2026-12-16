"""Shared utilities for timing, memory management, and artifact persistence."""

from __future__ import annotations

import gc
import os
import pickle
import shutil
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


@contextmanager
def timer(name: str) -> Iterator[None]:
    """Context manager that logs elapsed wall time for a code block."""
    t0 = time.perf_counter()
    print(f"[TIMER] Start: {name}")
    try:
        yield
    finally:
        dt = time.perf_counter() - t0
        print(f"[TIMER] Done : {name} ({dt:.2f}s)")


def save_pickle(obj: Any, path: Path | str) -> Path:
    """Persist an object to pickle using protocol 4+."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    return out_path


def load_pickle(path: Path | str) -> Any:
    """Load an object from pickle."""
    with open(path, "rb") as f:
        return pickle.load(f)


def free_memory(*objs: Any) -> None:
    """Explicitly trigger garbage collection after deleting large references."""
    for obj in objs:
        del obj
    gc.collect()


def safe_copy_file(src_path: Path | str, dst_path: Path | str, retries: int = 3) -> Path:
    """Copy a file safely (including onto Google Drive FUSE mounts) with verification & retry."""
    src = Path(src_path)
    dst = Path(dst_path)
    expected_sz = src.stat().st_size
    for attempt in range(max(1, retries)):
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            if dst.is_file() and dst.stat().st_size == expected_sz:
                return dst
            raise OSError(f"Size mismatch after copy to {dst}")
        except Exception as exc:
            if attempt == max(1, retries) - 1:
                raise
            print(f"[WARN] File sync retry {attempt + 1}/{max(1, retries) - 1} for {dst}: {exc}", flush=True)
            time.sleep(1.5)
    return dst


def safe_write_text(text: str, dst_path: Path | str, encoding: str = "utf-8") -> Path:
    """Write text atomically via local /tmp staging when targeting Drive FUSE, with verify + retry."""
    dst = Path(dst_path)
    is_drive = str(dst).startswith("/content/drive")
    if not is_drive:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, "w", encoding=encoding) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        return dst
    fd, tmp_name = tempfile.mkstemp(prefix=f"{dst.stem}_", suffix=dst.suffix or ".tmp", dir="/tmp")
    tmp_p = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        return safe_copy_file(tmp_p, dst)
    finally:
        tmp_p.unlink(missing_ok=True)


def safe_save_csv_df(df: Any, dst_path: Path | str) -> Path:
    """Persist a DataFrame CSV safely via local /tmp staging when targeting Drive FUSE."""
    dst = Path(dst_path)
    is_drive = str(dst).startswith("/content/drive")
    if not is_drive:
        dst.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(dst, index=False)
        return dst
    fd, tmp_name = tempfile.mkstemp(prefix=f"{dst.stem}_", suffix=".csv", dir="/tmp")
    os.close(fd)
    tmp_p = Path(tmp_name)
    try:
        df.to_csv(tmp_p, index=False)
        return safe_copy_file(tmp_p, dst)
    finally:
        tmp_p.unlink(missing_ok=True)
