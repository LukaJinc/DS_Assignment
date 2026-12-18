"""Airflow DAGs of the recommender pipeline. Airflow only SCHEDULES: every task starts the job image (recsys-job) and runs one CLI step, the same command a person
types (`docker compose run --rm job python -m src.pipeline.cli <step>`). No logic lives here.

  daily_features    @daily   etl --as-of <day>  ->  check_freshness  ->  score         the daily job: refresh the Delta store for the day, prove it is on the
                                                                                          latest version, score the candidates with the registered champion
  store_backfill    manual   etl --backfill     ->  check_freshness                      (re)build every partition of the store
  recsys_bootstrap  manual   bootstrap                                                   everything, in dependency order, skipping what already exists

Trigger by hand with a given day:  airflow dags trigger daily_features --conf '{"as_of": "2026-01-01"}'
The raw data ends 2025-12-31, so days after 2026-01-01 re-use the final data (tenure keeps advancing): the daily job is a demonstration of the mechanics.
Tasks start sibling containers through the Docker socket, so bind mounts must be HOST paths: RECSYS_HOST_DIR is the repository's path on the host."""
import os
from datetime import datetime
from pathlib import Path

from airflow.providers.docker.operators.docker import DockerOperator
from airflow.sdk import DAG
from docker.types import Mount

HOST = os.environ["RECSYS_HOST_DIR"]


def host_path(p: str) -> str: return p if os.path.isabs(p) else str(Path(HOST) / p.removeprefix("./"))


DATA, LOCAL = host_path(os.environ.get("RECSYS_DATA_DIR", "./data")), host_path(os.environ.get("RECSYS_LOCAL_DIR", "./.local"))
MOUNTS = [Mount(target="/app/src", source=f"{HOST}/src", type="bind", read_only=True), Mount(target="/app/registry", source=f"{HOST}/registry", type="bind", read_only=True),
          Mount(target="/app/reports", source=f"{HOST}/reports", type="bind", read_only=True), Mount(target="/app/requirements-job.txt", source=f"{HOST}/requirements-job.txt", type="bind", read_only=True),
          Mount(target="/app/data", source=DATA, type="bind", read_only=True), Mount(target="/app/.local", source=LOCAL, type="bind")]
ENV = {"RECSYS_STORE": "/app/.local/store", "RECSYS_WORK": "/app/.local/work", "RECSYS_EXPERIMENT_PREFIX": os.environ.get("RECSYS_EXPERIMENT_PREFIX", ""),
       **{k: os.environ.get(k, "") for k in ("MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD", "MLFLOW_TRACKING_TOKEN")}}
AS_OF = "{{ dag_run.conf.get('as_of', ds) if dag_run and dag_run.conf else ds }}"


def step(task_id: str, *args: str) -> DockerOperator:
    return DockerOperator(task_id=task_id, image="recsys-job:latest", command=["python", "-m", "src.pipeline.cli", *args], docker_url="unix://var/run/docker.sock", network_mode="recsys-net",
                          mounts=MOUNTS, environment=ENV, working_dir="/app", auto_remove="success", mount_tmp_dir=False, tty=False)


COMMON = dict(catchup=False, max_active_runs=1, tags=["recsys"], default_args={"retries": 0})

with DAG("daily_features", schedule="@daily", start_date=datetime(2026, 1, 1), **COMMON) as daily:
    etl, fresh, score = step("etl", "etl", "--as-of", AS_OF), step("check_freshness", "check_freshness", "--as-of", AS_OF), step("score", "score", "--as-of", AS_OF)
    etl >> fresh >> score

with DAG("store_backfill", schedule=None, start_date=datetime(2026, 1, 1), **COMMON) as backfill:
    step("etl", "etl", "--backfill") >> step("check_freshness", "check_freshness", "--backfill")

with DAG("recsys_bootstrap", schedule=None, start_date=datetime(2026, 1, 1), **COMMON) as bootstrap:
    step("bootstrap", "bootstrap")
