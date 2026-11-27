from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from app.config import settings


class LocalObjectStore:
    def __init__(self, root: Path | None = None):
        self.root = Path(root or settings.UPLOAD_ROOT)

    def _path(self, key: str) -> Path:
        return self.root / key

    def put_pdf(self, key: str, data: bytes, content_type: str = "application/pdf") -> None:
        dest = self._path(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)

    def get_bytes(self, key: str) -> bytes:
        path = self._path(key)
        if not path.exists():
            raise FileNotFoundError(key)
        return path.read_bytes()

    def exists(self, key: str) -> bool:
        return self._path(key).exists()

    def ping(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        probe = self.root / ".health"
        probe.write_text("ok")

    @contextmanager
    def open_temp(self, key: str) -> Iterator[Path]:
        path = self._path(key)
        if not path.exists():
            raise FileNotFoundError(key)
        yield path
