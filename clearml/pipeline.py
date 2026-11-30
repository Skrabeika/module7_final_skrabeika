"""ClearML-пайплайн итогового проекта модуля 7: предсказание стоимости поездки.

Шаги:
  load_data   -> читает датасет, подготовленный Airflow-DAG'ом (processed_data/ в S3),
                 делит на train/test.
  train_*     -> четыре модели обучаются ПАРАЛЛЕЛЬНО, каждая в своём поде ClearML Agent:
                 три GradientBoostingRegressor с разными гиперпараметрами
                 (n_estimators, learning_rate, max_depth) и LinearRegression как baseline.
  evaluate    -> собирает RMSE/MAE/R2 всех моделей, строит таблицу и график сравнения,
                 выбирает модель с минимальным RMSE.
  save_model  -> сохраняет лучшую модель через OutputModel; веса автоматически
                 уходят в S3 (default_output_uri из clearml.conf агента). Модель
                 получает тег с commit id репозитория.

Гиперпараметры заданы в MODEL_CONFIGS и продублированы как параметры пайплайна
(pipe.add_parameter), поэтому их можно поменять в UI ClearML при запуске New Run.

Запуск (контроллер и все шаги выполняются агентом в Kubernetes, очередь default):
    python clearml/pipeline.py
"""

import os
import subprocess

from clearml import PipelineController

# --- Данные: результат DAG final_task_dag.py ---
BUCKET = os.getenv("S3_BUCKET", "mlops-bucket-8-1-4-20261123-ff037a1b1a4b")
DATA_KEY = "processed_data/uber_processed.csv"

# --- Гиперпараметры параллельных экспериментов ---
MODEL_CONFIGS = {
    "gb_small": {"n_estimators": 50, "learning_rate": 0.10, "max_depth": 3},
    "gb_medium": {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 4},
    "gb_large": {"n_estimators": 300, "learning_rate": 0.03, "max_depth": 5},
}

# Пакеты, которые агент ставит в окружение каждого шага.
# clearml[s3] тянет boto3 (нужен для S3 output_uri), s3fs нужен pandas для s3://.
STEP_PACKAGES = [
    "clearml[s3]==2.0.2",
    "pandas==2.3.2",
    "scikit-learn==1.7.1",
    "numpy",
    "joblib",
    "s3fs==2025.9.0",
    "fsspec==2025.9.0",
]


# ---------- Шаг 1. load_data ----------
def load_data(bucket, key, test_size, random_state):
    import pandas as pd
    from sklearn.model_selection import train_test_split

    features = [
        "pickup_latitude",
        "pickup_longitude",
        "dropoff_latitude",
        "dropoff_longitude",
        "passenger_count",
        "trip_distance_km",
    ]
    target = "fare_amount"

    # Адрес S3 Яндекса; ключи приходят из AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY
    # (блок environment в clearml.conf агента)
    storage_options = {"client_kwargs": {"endpoint_url": "https://storage.yandexcloud.net"}}
    path = f"s3://{bucket}/{key}"
    df = pd.read_csv(path, storage_options=storage_options)
    print(f"Loaded {len(df)} rows from {path}")

    X = df[features]
    y = df[target].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=float(test_size), random_state=int(random_state)
    )
    print(f"train={len(X_train)} test={len(X_test)} features={features}")

    data = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "features": features,
    }
    return data


# ---------- Шаг 2. train_models (запускается параллельно с разными параметрами) ----------
def train_model(data, model_name, n_estimators, learning_rate, max_depth):
    import numpy as np
    from clearml import Task
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    # Параметры приходят из пайплайна строками
    params = {
        "n_estimators": int(n_estimators),
        "learning_rate": float(learning_rate),
        "max_depth": int(max_depth),
    }

    if model_name == "linear":
        regressor = LinearRegression()
        params = {}
    else:
        regressor = GradientBoostingRegressor(random_state=42, **params)

    # Та же схема, что в src/service/train_and_save_model.py: масштабирование + регрессор
    model = Pipeline(steps=[("scaler", StandardScaler()), ("regressor", regressor)])
    model.fit(data["X_train"], data["y_train"])

    y_pred = model.predict(data["X_test"])
    metrics = {
        "model_name": model_name,
        **params,
        "rmse": float(np.sqrt(mean_squared_error(data["y_test"], y_pred))),
        "mae": float(mean_absolute_error(data["y_test"], y_pred)),
        "r2": float(r2_score(data["y_test"], y_pred)),
    }
    print(f"{model_name}: {metrics}")

    task = Task.current_task()
    if task is not None:
        logger = task.get_logger()
        for name in ("rmse", "mae", "r2"):
            logger.report_single_value(name, metrics[name])

    return model, metrics


# ---------- Шаг 3. evaluate ----------
def evaluate(model_a, metrics_a, model_b, metrics_b, model_c, metrics_c, model_d, metrics_d):
    import pandas as pd
    from clearml import Task

    candidates = [
        (model_a, metrics_a),
        (model_b, metrics_b),
        (model_c, metrics_c),
        (model_d, metrics_d),
    ]
    table = pd.DataFrame([m for _, m in candidates]).sort_values("rmse").reset_index(drop=True)
    print("Сравнение моделей (меньше RMSE лучше):")
    print(table.to_string())

    best_model, best_metrics = min(candidates, key=lambda c: c[1]["rmse"])
    print(f"Лучшая модель: {best_metrics['model_name']} RMSE={best_metrics['rmse']:.4f}")

    task = Task.current_task()
    if task is not None:
        logger = task.get_logger()
        logger.report_table(title="Models comparison", series="metrics", iteration=0, table_plot=table)
        logger.report_histogram(
            title="RMSE comparison",
            series="rmse",
            values=table["rmse"].tolist(),
            xlabels=table["model_name"].tolist(),
            xaxis="model",
            yaxis="RMSE",
        )
        logger.report_single_value("best_rmse", best_metrics["rmse"])
        task.upload_artifact("best_model_name", best_metrics["model_name"])

    return best_model, best_metrics


# ---------- Шаг 4. save_model ----------
def save_model(best_model, best_metrics, git_commit):
    import json

    import joblib
    from clearml import OutputModel, Task

    task = Task.current_task()

    # Версионируем модель по commit id репозитория: он передаётся параметром
    # пайплайна (шаги-функции запускаются без клона репозитория)
    commit = str(git_commit or "")
    if not commit:
        try:
            commit = task.data.script.version_num or ""
        except Exception:
            pass
    tags = ["best", f"model:{best_metrics['model_name']}"]
    if commit:
        tags.append(f"commit:{commit[:8]}")

    output_model = OutputModel(
        task=task,
        name=f"taxi-fare-{best_metrics['model_name']}",
        framework="ScikitLearn",
        tags=tags,
        comment=json.dumps(best_metrics),
        config_dict={k: v for k, v in best_metrics.items() if k not in ("rmse", "mae", "r2")},
    )
    joblib.dump(best_model, "model.pkl")
    # Веса уходят в S3: default_output_uri задан в clearml.conf агента
    output_model.update_weights("model.pkl")
    # Загрузка идёт в фоне: без ожидания .url вернёт заглушку "uploading_file"
    output_model.wait_for_uploads()

    best_model_info = {
        "model_id": output_model.id,
        "model_url": output_model.url,
        "model_name": best_metrics["model_name"],
        "rmse": best_metrics["rmse"],
        "commit": commit,
    }
    print(f"Best model saved: {best_model_info}")
    task.upload_artifact("best_model_info", best_model_info)
    return best_model_info


def current_git_commit() -> str:
    """Commit репозитория, из которого собирается пайплайн (для тега модели)."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return ""


# ---------- Сборка пайплайна ----------
pipe = PipelineController(
    name="Taxi fare: train and select best model",
    project="taxi-final",
    version="1.0.0",
)
pipe.set_default_execution_queue("default")

# Параметры пайплайна: редактируются в UI при New Run
pipe.add_parameter("bucket", BUCKET, description="S3-бакет с обработанными данными")
pipe.add_parameter("data_key", DATA_KEY, description="Ключ датасета, подготовленного Airflow")
pipe.add_parameter("git_commit", current_git_commit(), description="commit репозитория для версионирования модели")
pipe.add_parameter("test_size", 0.2)
pipe.add_parameter("random_state", 42)
for model_name, cfg in MODEL_CONFIGS.items():
    for param, value in cfg.items():
        pipe.add_parameter(f"{model_name}_{param}", value)

pipe.add_function_step(
    name="load_data",
    function=load_data,
    function_kwargs={
        "bucket": "${pipeline.bucket}",
        "key": "${pipeline.data_key}",
        "test_size": "${pipeline.test_size}",
        "random_state": "${pipeline.random_state}",
    },
    function_return=["data"],
    cache_executed_step=True,
    packages=STEP_PACKAGES,
)

# Параллельные эксперименты: зависят только от load_data, агент поднимает под на каждый
train_steps = []
for model_name in MODEL_CONFIGS:
    step = f"train_{model_name}"
    pipe.add_function_step(
        name=step,
        function=train_model,
        function_kwargs={
            "data": "${load_data.data}",
            "model_name": model_name,
            "n_estimators": f"${{pipeline.{model_name}_n_estimators}}",
            "learning_rate": f"${{pipeline.{model_name}_learning_rate}}",
            "max_depth": f"${{pipeline.{model_name}_max_depth}}",
        },
        function_return=["model", "metrics"],
        packages=STEP_PACKAGES,
    )
    train_steps.append(step)

pipe.add_function_step(
    name="train_linear",
    function=train_model,
    function_kwargs={
        "data": "${load_data.data}",
        "model_name": "linear",
        "n_estimators": 0,
        "learning_rate": 0,
        "max_depth": 0,
    },
    function_return=["model", "metrics"],
    packages=STEP_PACKAGES,
)
train_steps.append("train_linear")

evaluate_kwargs = {}
for letter, step in zip("abcd", train_steps):
    evaluate_kwargs[f"model_{letter}"] = f"${{{step}.model}}"
    evaluate_kwargs[f"metrics_{letter}"] = f"${{{step}.metrics}}"

pipe.add_function_step(
    name="evaluate",
    function=evaluate,
    function_kwargs=evaluate_kwargs,
    function_return=["best_model", "best_metrics"],
    packages=STEP_PACKAGES,
)

pipe.add_function_step(
    name="save_model",
    function=save_model,
    function_kwargs={
        "best_model": "${evaluate.best_model}",
        "best_metrics": "${evaluate.best_metrics}",
        "git_commit": "${pipeline.git_commit}",
    },
    function_return=["best_model_info"],
    packages=STEP_PACKAGES,
)

if __name__ == "__main__":
    # Контроллер тоже уезжает в очередь: локально только регистрируем пайплайн
    pipe.start(queue="default")
    print("Pipeline отправлен в очередь default")
