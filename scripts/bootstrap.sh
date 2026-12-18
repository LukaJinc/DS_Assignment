#!/usr/bin/env bash
# One command from the assignment's raw files to a populated MLflow: Delta store, experiments, registered models.
#
#   scripts/bootstrap.sh              build the store, log every experiment, register the three models (skips what already exists)
#   scripts/bootstrap.sh --force      rerun the steps even if their evidence is already in MLflow (the test month is never rerun)
#   scripts/bootstrap.sh --airflow    also start Airflow (UI http://localhost:8080) with the daily DAG
#
# Configuration is environment variables only, from the shell or from a .env file next to docker-compose.yml (see .env.example).
# MLFLOW_TRACKING_URI empty  -> a bundled MLflow server is started (UI http://localhost:5001)
# MLFLOW_TRACKING_URI set    -> that server is used and nothing is started; use an address the CONTAINER can reach
#                               (http://host.docker.internal:5000 for a server running on this machine)
set -euo pipefail
cd "$(dirname "$0")/.."

FORCE="" AIRFLOW=""
for a in "$@"; do
  case "$a" in
    --force) FORCE="--force" ;;
    --airflow) AIRFLOW=1 ;;
    -h|--help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $a (try --help)" >&2; exit 2 ;;
  esac
done

fail() { echo "ERROR: $*" >&2; exit 1; }

# .env is read the way compose reads it, but a variable already set in the shell wins
if [ -f .env ]; then
  while IFS='=' read -r k v; do
    case "$k" in ''|\#*) continue ;; esac
    [ -z "${!k+x}" ] && export "$k=$v"
  done < <(grep -E '^[A-Za-z_][A-Za-z0-9_]*=' .env)
fi

command -v docker >/dev/null || fail "Docker is not installed. Install Docker Desktop (https://docs.docker.com/get-docker/) or use the no-Docker path in README.md."
docker info >/dev/null 2>&1   || fail "The Docker daemon is not running. Start Docker Desktop and run this again."
docker compose version >/dev/null 2>&1 || fail "Docker Compose v2 is needed ('docker compose', not 'docker-compose')."

DATA_DIR="${RECSYS_DATA_DIR:-./data}"
missing=()
for f in clients.csv products_hist.csv transactions.csv merchants.csv loyalty_offers.csv base_loyalty_points.csv Credit_Card_Fact_Sheet.xlsx; do
  [ -f "$DATA_DIR/$f" ] || missing+=("$f")
done
[ ${#missing[@]} -eq 0 ] || fail "missing raw files in $DATA_DIR: ${missing[*]}
  Put the assignment's files there, or set RECSYS_DATA_DIR to the folder that holds them."

if [ -z "${MLFLOW_TRACKING_URI:-}" ]; then
  PORT="${MLFLOW_HOST_PORT:-5001}"
  if ! docker compose --profile mlflow ps --status running --services 2>/dev/null | grep -qx mlflow \
     && (command -v lsof >/dev/null && lsof -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1); then
    fail "port $PORT is in use. Set MLFLOW_HOST_PORT to a free port (macOS keeps 5000 for AirPlay Receiver)."
  fi
  echo "== bundled MLflow (UI http://localhost:$PORT)"
  docker compose --profile mlflow up -d --wait mlflow
else
  echo "== using MLflow at $MLFLOW_TRACKING_URI"
fi

echo "== job image"
docker compose build job

echo "== can the job reach MLflow?"
docker compose run --rm job python -m src.pipeline.cli ping

echo "== bootstrap: store, experiments, models"
docker compose run --rm job python -m src.pipeline.cli bootstrap $FORCE

if [ -n "$AIRFLOW" ]; then
  echo "== Airflow (UI http://localhost:${AIRFLOW_HOST_PORT:-8080})"
  docker compose --profile mlflow --profile airflow up -d --wait airflow
fi

echo
echo "Done."
[ -n "${MLFLOW_TRACKING_URI:-}" ] && echo "  MLflow:  $MLFLOW_TRACKING_URI" || echo "  MLflow:  http://localhost:${MLFLOW_HOST_PORT:-5001}"
[ -n "$AIRFLOW" ] && echo "  Airflow: http://localhost:${AIRFLOW_HOST_PORT:-8080}"
echo "  Stop:    docker compose --profile mlflow --profile airflow down"
