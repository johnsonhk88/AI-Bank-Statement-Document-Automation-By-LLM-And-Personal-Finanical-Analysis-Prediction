import hashlib


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tx_fingerprint(date: str, description: str, credit, debit) -> str:
    parts = f"{date}|{description}|{credit}|{debit}"
    return hashlib.sha256(parts.encode("utf-8")).hexdigest()[:32]
