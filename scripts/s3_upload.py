"""Загрузка файла в Yandex Object Storage.

Ключи берутся из переменных окружения AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY.

    python scripts/s3_upload.py <локальный файл> <bucket> <ключ в бакете>
    python scripts/s3_upload.py --list <bucket> [префикс]
"""

import os
import sys

import boto3

ENDPOINT = "https://storage.yandexcloud.net"
REGION = "ru-central1"


def client():
    for var in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        if not os.getenv(var):
            sys.exit(f"Не задана переменная окружения {var}")
    return boto3.client("s3", endpoint_url=ENDPOINT, region_name=REGION)


def main() -> None:
    if len(sys.argv) >= 3 and sys.argv[1] == "--list":
        bucket, prefix = sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "")
        resp = client().list_objects_v2(Bucket=bucket, Prefix=prefix)
        for obj in resp.get("Contents", []):
            print(f"{obj['Size']:>12}  {obj['Key']}")
        return

    if len(sys.argv) != 4:
        sys.exit(__doc__)
    local_path, bucket, key = sys.argv[1:4]
    client().upload_file(local_path, bucket, key)
    print(f"Uploaded {local_path} -> s3://{bucket}/{key}")


if __name__ == "__main__":
    main()
