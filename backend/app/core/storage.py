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
