"""Document object storage: local filesystem or S3-compatible (MinIO / AWS / R2)."""

from __future__ import annotations

import datetime
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol

from app.config import settings

_CHUNK = 64 * 1024


class ObjectNotFound(Exception):
    """Raised when a storage key does not exist."""


class ObjectStore(Protocol):
    def put(self, key: str, data: bytes, content_type: str = "application/pdf") -> None: ...

    def get(self, key: str) -> bytes: ...

    def exists(self, key: str) -> bool: ...

    def delete(self, key: str) -> None: ...

    def iter_stream(self, key: str, chunk_size: int = _CHUNK) -> Iterator[bytes]: ...

    def as_local_path(self, key: str) -> Iterator[str]: ...

    def health(self) -> bool: ...


def make_object_key(doc_id: uuid.UUID | None = None) -> str:
    now = datetime.datetime.now(datetime.UTC)
    doc_id = doc_id or uuid.uuid4()
    return f"uploads/{now.year}/{now.month:02d}/{doc_id}.pdf"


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


class LocalFilesystemStore:
    def __init__(self, root: Path):
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        if Path(key).is_absolute() or ".." in Path(key).parts:
            raise ValueError(f"invalid storage key: {key}")
        dest = (self.root / key).resolve()
        if not dest.is_relative_to(self.root.resolve()):
            raise ValueError(f"invalid storage key: {key}")
        return dest

    def put(self, key: str, data: bytes, content_type: str = "application/pdf") -> None:
        dest = self._path(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)

    def get(self, key: str) -> bytes:
        dest = self._path(key)
        if not dest.is_file():
            raise ObjectNotFound(key)
        return dest.read_bytes()

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()

    def delete(self, key: str) -> None:
        dest = self._path(key)
        if dest.is_file():
            dest.unlink()

    def iter_stream(self, key: str, chunk_size: int = _CHUNK) -> Iterator[bytes]:
        dest = self._path(key)
        if not dest.is_file():
            raise ObjectNotFound(key)

        def _chunks() -> Iterator[bytes]:
            with dest.open("rb") as fh:
                while True:
                    chunk = fh.read(chunk_size)
                    if not chunk:
                        break
                    yield chunk

        return _chunks()

    @contextmanager
    def as_local_path(self, key: str) -> Iterator[str]:
        dest = self._path(key)
        if not dest.is_file():
            raise ObjectNotFound(key)
        yield str(dest)

    def health(self) -> bool:
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            probe = self.root / ".health"
            probe.write_text("ok")
            probe.unlink(missing_ok=True)
            return True
        except OSError:
            return False


class S3ObjectStore:
    def __init__(
        self,
        *,
        bucket: str,
        region: str = "us-east-1",
        access_key: str = "",
        secret_key: str = "",
        endpoint_url: str = "",
        force_path_style: bool = False,
        server_side_encryption: str | None = None,
        create_bucket_if_missing: bool = False,
    ):
        import boto3
        from botocore.config import Config
        from botocore.exceptions import ClientError

        if not bucket:
            raise ValueError("S3_BUCKET is required when STORAGE_BACKEND=s3")

        self._bucket = bucket
        self._sse = server_side_encryption
        self._ClientError = ClientError

        client_kwargs: dict = {
            "service_name": "s3",
            "region_name": region,
            "config": Config(
                signature_version="s3v4",
                s3={"addressing_style": "path" if force_path_style else "auto"},
            ),
        }
        if access_key and secret_key:
            client_kwargs["aws_access_key_id"] = access_key
            client_kwargs["aws_secret_access_key"] = secret_key
        if endpoint_url:
            client_kwargs["endpoint_url"] = endpoint_url

        self._client = boto3.client(**client_kwargs)

        if create_bucket_if_missing:
            self._ensure_bucket()

    def _ensure_bucket(self) -> None:
        try:
            self._client.head_bucket(Bucket=self._bucket)
        except self._ClientError:
            self._client.create_bucket(Bucket=self._bucket)

    def _raise_not_found(self, key: str, exc: Exception) -> None:
        code = ""
        if hasattr(exc, "response"):
            code = str(exc.response.get("Error", {}).get("Code", ""))
        if code in {"404", "NoSuchKey", "NotFound", "NoSuchBucket"}:
            raise ObjectNotFound(key) from exc
        raise exc

    def put(self, key: str, data: bytes, content_type: str = "application/pdf") -> None:
        extra: dict = {
            "Bucket": self._bucket,
            "Key": key,
            "Body": data,
            "ContentType": content_type,
        }
        if self._sse:
            extra["ServerSideEncryption"] = self._sse
        self._client.put_object(**extra)

    def get(self, key: str) -> bytes:
        try:
            obj = self._client.get_object(Bucket=self._bucket, Key=key)
        except self._ClientError as exc:
            self._raise_not_found(key, exc)
            raise
        return obj["Body"].read()

    def exists(self, key: str) -> bool:
        try:
            self._client.head_object(Bucket=self._bucket, Key=key)
            return True
        except self._ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            if code in {"404", "NoSuchKey", "NotFound", "NoSuchBucket"}:
                return False
            raise

    def delete(self, key: str) -> None:
        self._client.delete_object(Bucket=self._bucket, Key=key)

    def iter_stream(self, key: str, chunk_size: int = _CHUNK) -> Iterator[bytes]:
        try:
            obj = self._client.get_object(Bucket=self._bucket, Key=key)
        except self._ClientError as exc:
            self._raise_not_found(key, exc)
            raise
        body = obj["Body"]

        def _chunks() -> Iterator[bytes]:
            try:
                while True:
                    chunk = body.read(chunk_size)
                    if not chunk:
                        break
                    yield chunk
            finally:
                body.close()

        return _chunks()

    @contextmanager
    def as_local_path(self, key: str) -> Iterator[str]:
        suffix = Path(key).suffix or ".pdf"
        tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        tmp_path = Path(tmp.name)
        tmp.close()
        try:
            try:
                self._client.download_file(self._bucket, key, str(tmp_path))
            except self._ClientError as exc:
                self._raise_not_found(key, exc)
                raise
            yield str(tmp_path)
        finally:
            tmp_path.unlink(missing_ok=True)

    def health(self) -> bool:
        try:
            self._client.head_bucket(Bucket=self._bucket)
            return True
        except self._ClientError:
            return False


def build_store(cfg=settings) -> ObjectStore:
    backend = (cfg.STORAGE_BACKEND or "local").strip().lower()
    if backend == "local":
        return LocalFilesystemStore(Path(cfg.UPLOAD_ROOT).parent)
    if backend == "s3":
        endpoint = (cfg.S3_ENDPOINT_URL or "").strip()
        return S3ObjectStore(
            bucket=cfg.S3_BUCKET,
            region=cfg.S3_REGION,
            access_key=cfg.S3_ACCESS_KEY,
            secret_key=cfg.S3_SECRET_KEY,
            endpoint_url=endpoint,
            force_path_style=cfg.S3_FORCE_PATH_STYLE,
            server_side_encryption="AES256" if not endpoint else None,
            create_bucket_if_missing=bool(endpoint),
        )
    raise ValueError(f"Unknown STORAGE_BACKEND={cfg.STORAGE_BACKEND!r}; use 'local' or 's3'")


_store: ObjectStore | None = None


def get_store() -> ObjectStore:
    global _store
    if _store is None:
        _store = build_store()
    return _store


def reset_store() -> None:
    global _store
    _store = None
