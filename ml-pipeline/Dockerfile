# ============================================================
# Imagen base: Apache Airflow 2.9.1 con Python 3.11
# Extiende la imagen oficial agregando las dependencias del
# proyecto (ML, MLflow, AWS SDK) y el código fuente.
# ============================================================

FROM apache/airflow:2.9.1-python3.11

# Metadatos
LABEL maintainer="mlops-team"
LABEL description="Airflow + dependencias ML para pipeline CU Venta"

# Cambiar a root para instalar dependencias del sistema
USER root

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libgomp1 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Volver al usuario airflow para pip install
USER airflow

# Copiar solo requirements primero para aprovechar cache de Docker
COPY requirements.txt /opt/airflow/requirements.txt

RUN pip install --no-cache-dir -r /opt/airflow/requirements.txt

# Copiar código fuente del pipeline
COPY src/ /opt/airflow/src/
COPY config/ /opt/airflow/config/

# PYTHONPATH para que Airflow encuentre src.*
ENV PYTHONPATH="/opt/airflow:${PYTHONPATH}"

WORKDIR /opt/airflow
