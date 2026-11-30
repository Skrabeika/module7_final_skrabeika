# Module 7 Final: MLOps-пайплайн для сервиса такси

Итоговый проект модуля «Оркестрация ML-пайплайнов». Данные о поездках Uber
обрабатываются DAG'ом в Airflow, затем ClearML-пайплайн параллельно обучает
несколько моделей на агенте в Kubernetes, выбирает лучшую и сохраняет её в S3.

Описание самого сервиса (FastAPI + обучение `model.pkl`) см. в [README_service.md](README_service.md).

## Структура проекта

```
├── airflow/final_task_dag.py   DAG обработки данных (шаг 2)
├── clearml/pipeline.py         ClearML-пайплайн обучения и выбора модели (шаг 3)
├── src/                        сервис предсказания и скрипт обучения
└── screenshots/                скриншоты для проверки
```

## Шаг 1. Инфраструктура

| Компонент | Где | Как |
|---|---|---|
| ClearML Server | ВМ Yandex Cloud, docker compose | web 8090, api 8008, files 8081 |
| Airflow 3.0.6 | ВМ Yandex Cloud, docker compose | `/opt/airflow`, DAG'и в `dags/` |
| ClearML Agent | Kubernetes, Helm-чарт `clearml/clearml-agent` 5.3.3 | release `cml-agent`, очередь `default` |

Агент установлен в учебный namespace с политикой PodSecurity `restricted`,
поэтому чарт доработан: RBAC-шаблон оставлен только с ServiceAccount (Role создавать
нельзя), агент и поды задач запускаются не от root (`runAsUser: 1000`, `seccomp
RuntimeDefault`, `capabilities drop ALL`), образ задач `python:3.12`.
Агент получает `clearml.conf` из Secret `clearml-secret-sdk`, в нём настроен доступ
к S3 (`sdk.aws.s3`, `default_output_uri: s3://…/<bucket>/`) и к GitLab для клонирования
репозитория. Агент работает в режиме k8s glue: на каждую задачу из очереди
поднимается отдельный под, поэтому параллельные шаги пайплайна выполняются
одновременно на разных агентах.

На namespace действует квота `limits.cpu=2` и `requests.cpu=500m`, а LimitRange по
умолчанию выдаёт каждому поду 100m/500m. С такими значениями одновременно помещались
только два пода обучения, остальные шаги отклонялись с `exceeded quota`. Поэтому в
values чарта заданы явные ресурсы: агент 50m/200m, поды задач 50m/350m CPU, чтобы
контроллер и четыре параллельных шага укладывались в квоту (requests 300m из 500m,
limits 1.95 из 2 CPU).

![ClearML и Airflow](screenshots/01_clearml_pipeline.png)
![Airflow UI](screenshots/02_airflow_dags.png)
![ClearML Agent в Workers & Queues](screenshots/03_clearml_agent_worker.png)
![Helm release](screenshots/04_helm_list.png)
![Под агента](screenshots/04_agent_pod.png)

## Шаг 2. Airflow DAG `final_task_dag`

Файл: [airflow/final_task_dag.py](airflow/final_task_dag.py). Расписание `@hourly`,
Connection `aws_default` (Yandex Object Storage, endpoint `storage.yandexcloud.net`).

| Задача | Что делает |
|---|---|
| `check_raw_file_in_s3` | S3KeySensor ждёт `raw_data/uber.csv` в бакете |
| `extract_data` | скачивает исходный csv через S3Hook |
| `validate_and_transform` | оставляет 7 нужных колонок, убирает пропуски и дубли, валидирует Pandera-схемой `taxi_schema` из урока «DataValidation. Библиотека Pandera» (невалидные строки отбрасываются и попадают в отчёт), фильтрует координаты по Нью-Йорку, добавляет признак `trip_distance_km` |
| `load_data` | выгружает `processed_data/uber_processed.csv` и `processed_data/uber_validation_report.csv` в S3 |
| `check_processed_file_in_s3` | S3KeySensor проверяет, что обработанный файл появился |

Результат на `uber.csv` (200 000 строк): схема отбросила 738 строк
(708 с `passenger_count = 0`, 17 с отрицательной ценой, 9 с долготой вне диапазона),
фильтр координат ещё около 4 000; в S3 ушло 195 103 строки.

![DAG в Airflow](screenshots/05_airflow_final_dag.png)
![Лог DAG](screenshots/06_airflow_dag_log.png)
![Обработанные данные в S3](screenshots/07_s3_processed_data.png)

## Шаг 3. ClearML-пайплайн `clearml/pipeline.py`

Файл: [clearml/pipeline.py](clearml/pipeline.py). Построен на `PipelineController`,
проект `taxi-final`. Контроллер и все шаги выполняются ClearML Agent в Kubernetes.

```
load_data ──┬── train_gb_small  ──┐
            ├── train_gb_medium ──┤
            ├── train_gb_large  ──┼── evaluate ── save_model
            └── train_linear    ──┘
```

| Шаг | Что делает |
|---|---|
| `load_data` | читает `processed_data/uber_processed.csv` (результат DAG) из S3, делит на train/test 80/20 |
| `train_*` | четыре шага запускаются параллельно, каждый в своём поде: три `GradientBoostingRegressor` с разными гиперпараметрами и `LinearRegression` как baseline (та же схема `StandardScaler + регрессор`, что в `src/service/train_and_save_model.py`). Каждый шаг считает RMSE, MAE, R² на тесте |
| `evaluate` | собирает метрики всех моделей, строит таблицу и гистограмму RMSE (Plots), выбирает модель с минимальным RMSE |
| `save_model` | сохраняет лучшую модель через `OutputModel.update_weights`; веса автоматически загружаются в S3 (`default_output_uri` агента). Модель получает теги `best`, `model:<имя>` и `commit:<git sha>` (commit берётся из параметра пайплайна `git_commit`, который заполняется при запуске из репозитория); ID и URL модели сохраняются в артефакт `best_model_info` |

### Как задаются гиперпараметры

Наборы заданы в словаре `MODEL_CONFIGS` в `clearml/pipeline.py`:

| Шаг | n_estimators | learning_rate | max_depth |
|---|---|---|---|
| `train_gb_small` | 50 | 0.10 | 3 |
| `train_gb_medium` | 150 | 0.05 | 4 |
| `train_gb_large` | 300 | 0.03 | 5 |
| `train_linear` | baseline без гиперпараметров | | |

Каждое значение продублировано как параметр пайплайна (`pipe.add_parameter`,
например `gb_medium_n_estimators`) и передаётся в шаг через `${pipeline.<имя>}`.
Поэтому в UI ClearML можно нажать **New Run**, поменять любой параметр в разделе
Parameters и перезапустить пайплайн без правки кода. Там же задаются `bucket`,
`data_key`, `test_size` и `random_state`.

### Результаты запуска

Метрики на отложенной выборке (20 % от 195 103 строк), таблица из шага `evaluate`:

| Модель | n_estimators | learning_rate | max_depth | RMSE | MAE | R² |
|---|---|---|---|---|---|---|
| **gb_large** | 300 | 0.03 | 5 | **4.183** | 2.152 | 0.814 |
| gb_medium | 150 | 0.05 | 4 | 4.229 | 2.199 | 0.810 |
| gb_small | 50 | 0.10 | 3 | 4.332 | 2.270 | 0.801 |
| linear (baseline) | | | | 5.516 | 2.499 | 0.677 |

Лучшая модель `gb_large` сохранена шагом `save_model` как `taxi-fare-gb_large`
(Model ID `f96a43d2…`). Веса в S3:
`taxi-final/.pipelines/Taxi fare: train and select best model/save_model.<task_id>/models/model.pkl`
(1,3 МБ). Рядом, в `artifacts/best_model_info/`, лежит артефакт с ID модели и метриками.

### Запуск

```bash
# локальное окружение нужно только для регистрации пайплайна
uv venv && uv pip install "clearml[s3]==2.0.2"
.venv/bin/python clearml/pipeline.py
```

Скрипт создаёт задачу контроллера и отправляет её в очередь `default`; дальше всё
делает агент: клонирует репозиторий на текущем коммите, ставит пакеты из
`STEP_PACKAGES` и поднимает отдельный под на каждый шаг.

### Как проверить результат

1. **Pipelines → taxi-final → Taxi fare: train and select best model**: запуск Completed,
   четыре шага `train_*` выполняются одновременно (в Workers & Queues в этот момент
   видно несколько активных воркеров).
2. Шаг **evaluate → Plots**: таблица `Models comparison` и гистограмма `RMSE comparison`;
   в Artifacts лежит `best_model_name`.
3. Шаг **save_model → Artifacts → Output Models**: модель `taxi-fare-<имя>` с тегами
   `best` и `commit:<sha>`; в артефакте `best_model_info` ID и URL модели.
4. **Projects → taxi-final → Models**: у модели MODEL URL вида `s3://storage.yandexcloud.net:443/<bucket>/taxi-final/…/model.pkl`.
5. В S3-бакете по этому пути лежит `model.pkl`.

![Пайплайн в ClearML](screenshots/08_clearml_pipeline_graph.png)
![Задача контроллера: репозиторий и commit](screenshots/08_clearml_controller_repo_commit.png)
![Execution Flow пайплайна](screenshots/08_clearml_execution_flow.png)
![Параллельные эксперименты: поды шагов в Kubernetes](screenshots/09_clearml_parallel_steps.png)
![Сравнение метрик](screenshots/10_clearml_evaluate_plots.png)
![Лучшая модель](screenshots/11_clearml_best_model.png)
![Артефакт best_model_info](screenshots/11_clearml_best_model_info.png)
![Модель в S3](screenshots/12_s3_model.png)

## Чек-лист

| Must have | Статус |
|---|---|
| ClearML и Airflow развёрнуты на ВМ | да |
| ClearML Agent развёрнут и активен | да, Helm в Kubernetes |
| Шаги load_data → train_models → evaluate → save_model | да |
| Эксперименты параллельно с разными гиперпараметрами | да, 4 шага в отдельных подах |
| Лучшая модель определяется автоматически | да, минимальный RMSE в `evaluate` |
| Лучшая модель сохраняется в S3 | да, `OutputModel` + `default_output_uri` |

| Nice to have | Статус |
|---|---|
| Несколько агентов одновременно | да, k8s glue поднимает под на каждый шаг |
| Визуализация сравнения метрик | да, таблица и гистограмма в `evaluate` |
| Версионирование моделей по commit_id | да, тег `commit:<sha>` у OutputModel из параметра `git_commit` |
