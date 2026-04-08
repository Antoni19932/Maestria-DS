"""
DAG de Airflow para el pipeline completo de ML — CU Venta.

Etapas:
    1. ingest        — Descarga el CSV desde S3 (con versionado) al worker.
    2. preprocess    — Ejecuta src.preprocessing y genera train/test/val.
    3. validate_outputs — Verifica que los splits no estén vacíos y tienen el schema esperado.
    4. train         — Entrena XGBoost y registra experimento + modelo en MLflow.
    5. register_model — Transiciona el modelo a Staging en el Model Registry.

Variables de Airflow requeridas (Admin → Variables):
    S3_BUCKET_RAW          Bucket S3 con datos crudos.
    S3_KEY_RAW             Clave del objeto CSV en S3.
    S3_BUCKET_PROCESSED    Bucket S3 para artefactos procesados.
    MLFLOW_TRACKING_URI    URI del servidor MLflow.
    MLFLOW_EXPERIMENT_NAME Nombre del experimento (default: cu_venta_preprocessing).
    MLFLOW_MODEL_NAME      Nombre en Model Registry (default: cu_venta_xgb).

Conexiones de Airflow (Admin → Connections):
    aws_default    — credenciales AWS (Access Key + Secret Key + Region).
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.models import Variable
from airflow.operators.python import PythonOperator

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuración del DAG
# ---------------------------------------------------------------------------

DEFAULT_ARGS = {
    "owner": "mlops",
    "depends_on_past": False,
    "start_date": datetime(2024, 1, 1),
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": False,
}

# Directorio temporal compartido entre tareas (en el worker de Airflow)
WORKDIR = Path("/tmp/cu_venta_pipeline")

# ---------------------------------------------------------------------------
# Funciones de cada tarea
# ---------------------------------------------------------------------------


def task_ingest(**context) -> None:
    """
    Descarga el dataset desde S3 al worker.
    Pushea metadata de la versión S3 al XCom para trazabilidad downstream.
    """
    from src.ingestion import download_dataset, ensure_bucket_versioning

    bucket = Variable.get("S3_BUCKET_RAW")
    s3_key = Variable.get("S3_KEY_RAW")
    local_path = WORKDIR / "raw" / "Data_CU_venta.csv"

    ensure_bucket_versioning(bucket)
    version_info = download_dataset(
        bucket=bucket,
        s3_key=s3_key,
        local_path=local_path,
    )
    logger.info("Dataset descargado: %s", version_info)
    context["ti"].xcom_push(key="data_version_info", value=version_info)
    context["ti"].xcom_push(key="raw_path", value=str(local_path))


def task_preprocess(**context) -> None:
    """
    Ejecuta el pipeline de preprocesamiento y guarda los splits.
    Pushea las rutas de los splits al XCom.
    """
    from src.preprocessing import run_preprocessing

    raw_path = context["ti"].xcom_pull(key="raw_path", task_ids="ingest")
    output_dir = WORKDIR / "processed"

    df_train, df_test, df_val, metadata = run_preprocessing(data_path=raw_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = str(output_dir / "df_train.csv")
    test_path = str(output_dir / "df_test.csv")
    val_path = str(output_dir / "df_val.csv")

    df_train.to_csv(train_path, index=False)
    df_test.to_csv(test_path, index=False)
    df_val.to_csv(val_path, index=False)

    context["ti"].xcom_push(key="train_path", value=train_path)
    context["ti"].xcom_push(key="test_path", value=test_path)
    context["ti"].xcom_push(key="val_path", value=val_path)
    context["ti"].xcom_push(key="preprocessing_metadata", value={
        "nan_threshold": metadata["nan_threshold"],
        "dropped_columns_count": len(metadata["dropped_columns"]),
        "dropped_columns": metadata["dropped_columns"],
        "test_size": metadata["test_size"],
        "random_state": metadata["random_state"],
        "val_codmes": metadata["val_codmes"],
        "shapes": {k: list(v) for k, v in metadata["shapes"].items()},
    })

    logger.info(
        "Preprocesamiento completado. Shapes — train=%s | test=%s | val=%s",
        metadata["shapes"]["train"],
        metadata["shapes"]["test"],
        metadata["shapes"]["val"],
    )


def task_validate_outputs(**context) -> None:
    """
    Control de calidad: verifica que los splits tienen filas y el schema esperado.
    Falla el DAG si alguna validación no pasa.
    """
    import pandas as pd

    train_path = context["ti"].xcom_pull(key="train_path", task_ids="preprocess")
    test_path = context["ti"].xcom_pull(key="test_path", task_ids="preprocess")
    val_path = context["ti"].xcom_pull(key="val_path", task_ids="preprocess")

    required_cols = {"target", "p_codmes"}

    for name, path in [("train", train_path), ("test", test_path), ("val", val_path)]:
        df = pd.read_csv(path)

        if len(df) == 0:
            raise ValueError(f"Split '{name}' está vacío.")

        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Split '{name}' no tiene columnas requeridas: {missing}")

        nan_count = df.isnull().sum().sum()
        logger.info("Split '%s': %d filas | %d columnas | %d NaN totales", name, len(df), df.shape[1], nan_count)

    logger.info("Validación de outputs: OK")


def task_train(**context) -> None:
    """
    Entrena el modelo y registra todo en MLflow.
    """
    from src.training import train_and_log

    train_path = context["ti"].xcom_pull(key="train_path", task_ids="preprocess")
    test_path = context["ti"].xcom_pull(key="test_path", task_ids="preprocess")
    val_path = context["ti"].xcom_pull(key="val_path", task_ids="preprocess")
    data_version_info = context["ti"].xcom_pull(key="data_version_info", task_ids="ingest")
    preprocessing_metadata = context["ti"].xcom_pull(key="preprocessing_metadata", task_ids="preprocess")

    experiment_name = Variable.get("MLFLOW_EXPERIMENT_NAME", default_var="cu_venta_preprocessing")
    model_name = Variable.get("MLFLOW_MODEL_NAME", default_var="cu_venta_xgb")
    tracking_uri = Variable.get("MLFLOW_TRACKING_URI", default_var=None)

    run_id = train_and_log(
        train_path=train_path,
        test_path=test_path,
        val_path=val_path,
        experiment_name=experiment_name,
        model_name=model_name,
        data_version_info=data_version_info,
        preprocessing_params=preprocessing_metadata,
        mlflow_tracking_uri=tracking_uri,
    )

    context["ti"].xcom_push(key="mlflow_run_id", value=run_id)
    logger.info("Entrenamiento completado. MLflow run_id: %s", run_id)


def task_monitor(**context) -> None:
    """
    Monitoreo post-entrenamiento:
    - PSI de variables crudas (raw): train vs val.
    - PSI de variables preprocesadas (processed): train vs val.
    - PSI de deciles del score del modelo (train scores vs val scores).
    - AUC y Recall sobre la población de validación.

    Requiere que la tarea 'train' haya pusheado el run_id de MLflow para
    logear los artefactos dentro del mismo experimento.
    """
    import mlflow
    import mlflow.xgboost
    import pandas as pd
    import numpy as np
    from src.monitoring import run_monitoring

    train_path = context["ti"].xcom_pull(key="train_path", task_ids="preprocess")
    val_path = context["ti"].xcom_pull(key="val_path", task_ids="preprocess")
    run_id = context["ti"].xcom_pull(key="mlflow_run_id", task_ids="train")

    tracking_uri = Variable.get("MLFLOW_TRACKING_URI", default_var=None)
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    experiment_name = Variable.get("MLFLOW_EXPERIMENT_NAME", default_var="cu_venta_preprocessing")
    mlflow.set_experiment(experiment_name)

    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)

    # Separar features y target (misma lógica que training.py)
    id_cols = ["p_codmes", "key_value"]
    target_col = "target"
    drop_cols = [c for c in id_cols + [target_col] if c in df_train.columns]

    X_train = df_train.drop(columns=drop_cols)
    y_train = df_train[target_col]
    X_val = df_val.drop(columns=drop_cols)
    y_val = df_val[target_col]

    # Cargar modelo registrado desde el run de MLflow
    model_uri = f"runs:/{run_id}/model"
    model = mlflow.xgboost.load_model(model_uri)

    train_scores = model.predict_proba(X_train)[:, 1]
    val_scores = model.predict_proba(X_val)[:, 1]

    # Ejecutar monitoreo dentro del mismo run de MLflow para trazabilidad
    with mlflow.start_run(run_id=run_id):
        results = run_monitoring(
            df_train_raw=df_train,
            df_val_raw=df_val,
            df_train_processed=df_train,
            df_val_processed=df_val,
            y_train=y_train,
            y_val=y_val,
            train_scores=train_scores,
            val_scores=val_scores,
            output_dir="/tmp/monitoring",
            mlflow_active=True,
            id_cols=id_cols,
            target_col=target_col,
        )

    psi_score = results["psi_score"]
    metrics = results["model_metrics_val"]
    logger.info(
        "Monitoreo completado — PSI_score=%.4f | AUC=%.4f | Recall=%.4f",
        psi_score, metrics["auc"], metrics["recall"],
    )
    context["ti"].xcom_push(key="monitoring_results", value={
        "psi_score": psi_score,
        "val_auc": metrics["auc"],
        "val_recall": metrics["recall"],
    })


def task_register_model(**context) -> None:
    """
    Transiciona la versión más reciente del modelo registrado a 'Staging'.
    """
    import mlflow
    from mlflow.tracking import MlflowClient

    tracking_uri = Variable.get("MLFLOW_TRACKING_URI", default_var=None)
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    model_name = Variable.get("MLFLOW_MODEL_NAME", default_var="cu_venta_xgb")
    client = MlflowClient()

    versions = client.get_latest_versions(model_name, stages=["None"])
    if not versions:
        logger.warning("No hay versiones nuevas del modelo '%s' para promover.", model_name)
        return

    latest = versions[0]
    client.transition_model_version_stage(
        name=model_name,
        version=latest.version,
        stage="Staging",
        archive_existing_versions=True,
    )
    logger.info(
        "Modelo '%s' v%s promovido a Staging.",
        model_name,
        latest.version,
    )


# ---------------------------------------------------------------------------
# Definición del DAG
# ---------------------------------------------------------------------------

with DAG(
    dag_id="cu_venta_ml_pipeline",
    default_args=DEFAULT_ARGS,
    description="Pipeline completo: ingestión S3 → preprocesamiento → entrenamiento XGBoost → monitoreo PSI → registro MLflow",
    schedule_interval="@weekly",
    catchup=False,
    tags=["mlops", "cu_venta", "preprocessing", "xgboost", "monitoring"],
) as dag:

    ingest = PythonOperator(
        task_id="ingest",
        python_callable=task_ingest,
    )

    preprocess = PythonOperator(
        task_id="preprocess",
        python_callable=task_preprocess,
    )

    validate_outputs = PythonOperator(
        task_id="validate_outputs",
        python_callable=task_validate_outputs,
    )

    train = PythonOperator(
        task_id="train",
        python_callable=task_train,
    )

    monitor = PythonOperator(
        task_id="monitor",
        python_callable=task_monitor,
    )

    register_model = PythonOperator(
        task_id="register_model",
        python_callable=task_register_model,
    )

    # Orden del pipeline:
    # ingest → preprocess → validate_outputs → train → monitor → register_model
    ingest >> preprocess >> validate_outputs >> train >> monitor >> register_model
