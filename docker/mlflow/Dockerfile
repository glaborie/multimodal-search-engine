# MLflow tracking server with the Postgres and S3 drivers baked in.
#
# The upstream image ships neither, so compose used to `pip install` them on
# every container start: a network round-trip in the boot path, a fresh
# unpinned version each time, and a server that could not start at all
# offline. Pinning them here makes the image self-contained and the start
# deterministic.
ARG MLFLOW_VERSION=v3.17.2
FROM ghcr.io/mlflow/mlflow:${MLFLOW_VERSION}

# psycopg is the Postgres driver for the backend store; boto3 is what
# `--artifacts-destination s3://...` needs to reach the RustFS gateway.
RUN pip install --no-cache-dir \
        "psycopg[binary]==3.3.6" \
        "psycopg2-binary==2.9.13" \
        "boto3==1.43.118"
