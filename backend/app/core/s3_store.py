from __future__ import annotations

import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import boto3
from botocore.client import Config
from botocore.exceptions import ClientError

from app.config import settings


class S3ObjectStore:
    def __init__(self):
        kwargs: dict = {
            "aws_access_key_id": settings.S3_ACCESS_KEY or None,
            "aws_secret_access_key": settings.S3_SECRET_KEY or None,
            "region_name": settings.S3_REGION,
        }
        if settings.S3_ENDPOINT:
            kwargs["endpoint_url"] = settings.S3_ENDPOINT
        addressing = "path" if settings.S3_PATH_STYLE else "auto"
        self.client = boto3.client(
            "s3",
            config=Config(s3={"addressing_style": addressing}),
            **kwargs,
        )
        self.bucket = settings.S3_BUCKET

    def ensure_bucket(self) -> None:
        try:
            self.client.head_bucket(Bucket=self.bucket)
        except ClientError:
            self.client.create_bucket(Bucket=self.bucket)

    def put_pdf(self, key: str, data: bytes, content_type: str = "application/pdf") -> None:
        self.ensure_bucket()
        self.client.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=data,
            ContentType=content_type,
        )

    def get_bytes(self, key: str) -> bytes:
        try:
            resp = self.client.get_object(Bucket=self.bucket, Key=key)
        except ClientError as exc:
            raise FileNotFoundError(key) from exc
        return resp["Body"].read()

    def exists(self, key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError:
            return False

    def ping(self) -> None:
        self.ensure_bucket()
        self.client.list_objects_v2(Bucket=self.bucket, MaxKeys=1)

    @contextmanager
    def open_temp(self, key: str) -> Iterator[Path]:
        data = self.get_bytes(key)
        tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
        try:
            tmp.write(data)
            tmp.close()
            yield Path(tmp.name)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
