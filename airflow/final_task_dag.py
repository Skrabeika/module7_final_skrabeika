"""DAG итогового проекта модуля 7: обработка данных о поездках такси.

Шаги: ждём uber.csv в S3 -> скачиваем -> валидируем Pandera-схемой taxi_schema
(урок «DataValidation. Библиотека Pandera») -> трансформируем -> выгружаем
обратно в S3 по новому пути -> проверяем, что файл появился.

Расписание: каждый час. Обработанный датасет использует ClearML-пайплайн
(clearml/pipeline.py).
"""

import os
from datetime import datetime

import pandas as pd
from pandera.pandas import Check, Column, DataFrameSchema

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.providers.amazon.aws.hooks.s3 import S3Hook
from airflow.providers.amazon.aws.sensors.s3 import S3KeySensor

# --- Настройки S3 (бакет можно переопределить переменной окружения) ---
BUCKET_NAME = os.getenv("S3_BUCKET", "mlops-bucket-8-1-4-20261123-ff037a1b1a4b")
CONN_ID = "aws_default"

RAW_KEY = "raw_data/uber.csv"
PROCESSED_KEY = "processed_data/uber_processed.csv"
REPORT_KEY = "processed_data/uber_validation_report.csv"

LOCAL_DIR = "/tmp/final_task_data"
RAW_LOCAL = os.path.join(LOCAL_DIR, "uber.csv")
PROCESSED_LOCAL = os.path.join(LOCAL_DIR, "uber_processed.csv")
REPORT_LOCAL = os.path.join(LOCAL_DIR, "uber_validation_report.csv")

# Колонки, которые нужны схеме и модели (остальные: индекс и key, отбрасываем)
COLUMNS = [
    "pickup_datetime",
    "fare_amount",
    "pickup_longitude",
    "pickup_latitude",
    "dropoff_longitude",
    "dropoff_latitude",
    "passenger_count",
]


# ---------- Pandera-схема taxi_schema из урока про валидацию данных ----------
def strict_datetime_column(series: pd.Series) -> pd.Series:
    """Проверяем всю колонку на формат 'YYYY-MM-DD HH:MM:SS UTC'."""

    def is_strict_format(val) -> bool:
        try:
            datetime.strptime(str(val), "%Y-%m-%d %H:%M:%S UTC")
            return True
        except ValueError:
            return False

    return series.apply(is_strict_format)


taxi_schema = DataFrameSchema(
    columns={
        "pickup_datetime": Column(
            str,
            checks=Check(
                strict_datetime_column,
                error="pickup_datetime: не все значения в формате 'YYYY-MM-DD HH:MM:SS UTC'",
            ),
        ),
        "fare_amount": Column(float, checks=[Check.ge(0), Check.le(1000)]),
        "pickup_longitude": Column(float, checks=[Check.ge(-180), Check.le(180)]),
        "pickup_latitude": Column(float, checks=[Check.ge(-180), Check.le(180)]),
        "dropoff_longitude": Column(float, checks=[Check.ge(-180), Check.le(180)]),
        "dropoff_latitude": Column(float, checks=[Check.ge(-180), Check.le(180)]),
        "passenger_count": Column(int, checks=[Check.ge(1), Check.lt(10)]),
    },
    coerce=True,
    strict=True,
    ordered=False,
    # Невалидные строки не роняют DAG, а отбрасываются (как в DAG из урока)
    drop_invalid_rows=True,
)


# ---------- Задачи ----------
def extract_data(**context):
    """Extract: скачиваем исходный датасет из S3."""
    os.makedirs(LOCAL_DIR, exist_ok=True)
    s3_hook = S3Hook(aws_conn_id=CONN_ID)

    content = s3_hook.read_key(key=RAW_KEY, bucket_name=BUCKET_NAME)
    with open(RAW_LOCAL, "w", encoding="utf-8") as f:
        f.write(content)

    rows = sum(1 for _ in open(RAW_LOCAL, encoding="utf-8")) - 1
    print(f"Downloaded s3://{BUCKET_NAME}/{RAW_KEY} -> {RAW_LOCAL}, rows={rows}")
    return rows


def validate_and_transform(**context):
    """Transform: отбираем колонки, чистим, валидируем схемой taxi_schema."""
    df = pd.read_csv(RAW_LOCAL)
    print(f"Loaded {len(df)} rows, columns={list(df.columns)}")

    # Трансформация 1: только нужные колонки, без пропусков и дублей
    df = df[COLUMNS].dropna().drop_duplicates()
    print(f"After dropna/drop_duplicates: {len(df)} rows")

    # Валидация: невалидные строки отбрасываются (drop_invalid_rows=True),
    # отброшенные сохраняем в отчёт
    validated = taxi_schema.validate(df, lazy=True)
    report = df.loc[df.index.difference(validated.index)]
    df = validated
    print(f"Pandera validation: dropped {len(report)} invalid rows, kept {len(df)}")

    # Трансформация 2: координаты в пределах Нью-Йорка (выбросы вроде 0,0
    # проходят проверку схемы, но портят регрессию)
    df = df[
        df["pickup_longitude"].between(-75, -72)
        & df["dropoff_longitude"].between(-75, -72)
        & df["pickup_latitude"].between(40, 42)
        & df["dropoff_latitude"].between(40, 42)
    ].copy()
    print(f"After NYC bounding box filter: {len(df)} rows")

    # Трансформация 3: расстояние поездки в км (гаверсинус) как доп. признак
    df["trip_distance_km"] = haversine_km(
        df["pickup_latitude"], df["pickup_longitude"],
        df["dropoff_latitude"], df["dropoff_longitude"],
    )

    df.to_csv(PROCESSED_LOCAL, index=False)
    report.to_csv(REPORT_LOCAL, index=False)
    print(f"Processed data saved to {PROCESSED_LOCAL}; validation report rows={len(report)}")
    return {"rows": len(df), "invalid_rows": len(report)}


def haversine_km(lat1, lon1, lat2, lon2):
    import numpy as np

    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def load_data(**context):
    """Load: выгружаем обработанный датасет и отчёт валидации в S3."""
    s3_hook = S3Hook(aws_conn_id=CONN_ID)
    uploaded = []
    for local_path, key in ((PROCESSED_LOCAL, PROCESSED_KEY), (REPORT_LOCAL, REPORT_KEY)):
        s3_hook.load_file(filename=local_path, key=key, bucket_name=BUCKET_NAME, replace=True)
        uploaded.append(f"s3://{BUCKET_NAME}/{key}")
        print(f"Uploaded {local_path} -> s3://{BUCKET_NAME}/{key}")
    return uploaded


with DAG(
    "final_task_dag",
    description="Taxi data: S3 -> Pandera validation -> transform -> S3",
    start_date=datetime(2025, 9, 11),
    schedule="@hourly",
    tags=["SkrabeikaPiotr", "module7-final"],
    catchup=False,
) as dag:
    check_raw_file_in_s3 = S3KeySensor(
        task_id="check_raw_file_in_s3",
        bucket_name=BUCKET_NAME,
        bucket_key=RAW_KEY,
        aws_conn_id=CONN_ID,
        timeout=60,
        poke_interval=10,
        mode="poke",
    )

    extract = PythonOperator(task_id="extract_data", python_callable=extract_data)
    transform = PythonOperator(task_id="validate_and_transform", python_callable=validate_and_transform)
    load = PythonOperator(task_id="load_data", python_callable=load_data)

    check_processed_file_in_s3 = S3KeySensor(
        task_id="check_processed_file_in_s3",
        bucket_name=BUCKET_NAME,
        bucket_key=PROCESSED_KEY,
        aws_conn_id=CONN_ID,
        timeout=60,
        poke_interval=10,
        mode="poke",
    )

    check_raw_file_in_s3 >> extract >> transform >> load >> check_processed_file_in_s3
