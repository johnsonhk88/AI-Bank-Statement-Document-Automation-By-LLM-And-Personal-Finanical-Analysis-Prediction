import io
from pathlib import Path

import pytest

from app.core.hashing import sha256_bytes, sha256_file
from app.core.storage import (
    LocalFilesystemStore,
    ObjectNotFound,
    S3ObjectStore,
    make_object_key,
    read_upload_bytes,
)


def test_sha256_bytes_matches_file(tmp_path: Path):
    data = b"%PDF-1.4 test"
    path = tmp_path / "a.pdf"
    path.write_bytes(data)
    assert sha256_bytes(data) == sha256_file(str(path))


def test_read_upload_bytes_enforces_limit():
    payload = b"x" * 20
    assert read_upload_bytes(io.BytesIO(payload), max_bytes=20) == payload
    with pytest.raises(ValueError, match="size limit"):
        read_upload_bytes(io.BytesIO(b"x" * 21), max_bytes=20)


def test_make_object_key_layout():
    key = make_object_key()
    parts = key.split("/")
    assert parts[0] == "uploads"
    assert len(parts[1]) == 4 and parts[1].isdigit()
    assert len(parts[2]) == 2 and parts[2].isdigit()
    assert parts[3].endswith(".pdf")


def test_local_put_get_exists_delete(tmp_path: Path):
    store = LocalFilesystemStore(tmp_path)
    key = "uploads/2026/11/doc.pdf"
    store.put(key, b"%PDF-1.4 hello", content_type="application/pdf")
    assert store.exists(key)
    assert store.get(key) == b"%PDF-1.4 hello"
    assert store.health() is True
    chunks = b"".join(store.iter_stream(key))
    assert chunks == b"%PDF-1.4 hello"
    with store.as_local_path(key) as path:
        assert Path(path).read_bytes() == b"%PDF-1.4 hello"
        assert Path(path) == tmp_path / key
    store.delete(key)
    assert not store.exists(key)
    with pytest.raises(ObjectNotFound):
        store.get(key)


def test_local_rejects_path_traversal(tmp_path: Path):
    store = LocalFilesystemStore(tmp_path)
    with pytest.raises(ValueError, match="invalid storage key"):
        store.put("../secret.pdf", b"nope")


def test_local_missing_as_local_path(tmp_path: Path):
    store = LocalFilesystemStore(tmp_path)
    with pytest.raises(ObjectNotFound):
        with store.as_local_path("uploads/nope.pdf"):
            pass


def test_local_iter_stream_missing_raises_immediately(tmp_path: Path):
    store = LocalFilesystemStore(tmp_path)
    with pytest.raises(ObjectNotFound):
        store.iter_stream("uploads/nope.pdf")


def test_build_store_local(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace

    from app.core.storage import build_store

    cfg = SimpleNamespace(STORAGE_BACKEND="local", UPLOAD_ROOT=tmp_path / "uploads")
    (tmp_path / "uploads").mkdir()
    store = build_store(cfg)
    assert isinstance(store, LocalFilesystemStore)
    store.put("uploads/x.pdf", b"abc")
    assert store.get("uploads/x.pdf") == b"abc"


def test_build_store_rejects_unknown():
    from types import SimpleNamespace

    from app.core.storage import build_store

    with pytest.raises(ValueError, match="Unknown STORAGE_BACKEND"):
        build_store(SimpleNamespace(STORAGE_BACKEND="ftp"))


@pytest.fixture
def s3_store():
    moto = pytest.importorskip("moto")
    with moto.mock_aws():
        import boto3

        boto3.client("s3", region_name="us-east-1").create_bucket(Bucket="bankai-uploads")
        yield S3ObjectStore(
            bucket="bankai-uploads",
            region="us-east-1",
            access_key="testing",
            secret_key="testing",
            endpoint_url="",
            force_path_style=False,
            server_side_encryption=None,
            create_bucket_if_missing=False,
        )


def test_s3_put_get_stream_delete(s3_store: S3ObjectStore):
    key = "uploads/2026/11/doc.pdf"
    s3_store.put(key, b"%PDF-1.4 s3", content_type="application/pdf")
    assert s3_store.exists(key)
    assert s3_store.get(key) == b"%PDF-1.4 s3"
    assert s3_store.health() is True
    assert b"".join(s3_store.iter_stream(key)) == b"%PDF-1.4 s3"
    with s3_store.as_local_path(key) as path:
        assert Path(path).read_bytes() == b"%PDF-1.4 s3"
        assert path.endswith(".pdf")
    assert not Path(path).exists()
    s3_store.delete(key)
    assert not s3_store.exists(key)
    with pytest.raises(ObjectNotFound):
        s3_store.get(key)


def test_s3_missing_key(s3_store: S3ObjectStore):
    with pytest.raises(ObjectNotFound):
        s3_store.get("uploads/missing.pdf")
    with pytest.raises(ObjectNotFound):
        with s3_store.as_local_path("uploads/missing.pdf"):
            pass
