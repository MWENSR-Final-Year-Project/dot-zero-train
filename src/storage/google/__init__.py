from datetime import datetime
from typing import List
from google.cloud import storage


class GCSStorage:
    def __init__(self) -> None:
        self._client = None

    def _get_client(self):
        if self._client is None:
            self._client = storage.Client()
        return self._client

    def upload(self, bucket: str, blob_path: str, data: bytes) -> None:
        self._get_client().bucket(bucket).blob(blob_path).upload_from_string(data)

    def download(self, bucket: str, blob_path: str) -> bytes:
        return self._get_client().bucket(bucket).blob(blob_path).download_as_bytes()

    def list_prefix(self, bucket: str, prefix: str) -> List[str]:
        return [b.name for b in self._get_client().list_blobs(bucket, prefix=prefix)]

    def delete(self, bucket: str, blob_path: str) -> None:
        self._get_client().bucket(bucket).blob(blob_path).delete()

    def get_updated_time(self, bucket: str, blob_path: str) -> datetime | None:
        blob = self._get_client().bucket(bucket).get_blob(blob_path)
        if blob is None:
            return None
        return blob.updated
