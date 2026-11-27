from app.core.hashing import sha256_bytes, tx_fingerprint
from app.core.local_store import LocalObjectStore


def test_local_store_put_get_roundtrip(tmp_path):
    store = LocalObjectStore(root=tmp_path)
    key = "documents/abc.pdf"
    store.put_pdf(key, b"%PDF-1.4 fake")
    assert store.exists(key)
    assert store.get_bytes(key) == b"%PDF-1.4 fake"
    store.ping()
    with store.open_temp(key) as path:
        assert path.read_bytes() == b"%PDF-1.4 fake"


def test_sha256_and_fingerprint():
    assert len(sha256_bytes(b"hello")) == 64
    assert tx_fingerprint("2024-01-01", "Rent", None, 100) == tx_fingerprint("2024-01-01", "Rent", None, 100)
    assert tx_fingerprint("2024-01-01", "Rent", None, 100) != tx_fingerprint("2024-01-01", "Rent", None, 200)
