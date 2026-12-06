from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Protocol

from app.config import settings


class ObjectStore(Protocol):
    def put_pdf(self, key: str, data: bytes, content_type: str = "application/pdf") -> None: ...
    def get_bytes(self, key: str) -> bytes: ...
    def exists(self, key: str) -> bool: ...
    def ping(self) -> None: ...

    @contextmanager
    def open_temp(self, key: str) -> Iterator[Path]: ...


def get_store() -> ObjectStore:
    if settings.STORAGE_BACKEND == "s3":
        from app.core.s3_store import S3ObjectStore

        return S3ObjectStore()
    from app.core.local_store import LocalObjectStore

    return LocalObjectStore()


def read_upload_bytes(file_obj, max_bytes: int) -> bytes:
    """Read an upload stream, rejecting payloads larger than max_bytes."""
    buf = bytearray()
    while True:
        chunk = file_obj.read(1024 * 1024)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise ValueError("upload exceeds size limit")
    return bytes(buf)
