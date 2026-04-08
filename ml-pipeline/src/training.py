"""
Módulo de entrenamiento con tracking completo en MLflow.

Registra:
- Parámetros del modelo y del pipeline de preprocesamiento.
- Métricas de evaluación (AUC, accuracy, precision, recall, F1, logloss).
- Artefactos: modelo serializado, importancia de variables, datasets procesados.
- Trazabilidad de datos: S3 version_id del dataset de entrada.
- Modelo en el MLflow Model Registry para versionado y promoción a producción.

Entry point:
    python -m src.training \
        --train data/processed/df_train.csv \
        --test  data/processed/df_test.csv  \
        --val   data/processed/df_val.csv   \
        --experiment-name cu_venta_model
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import xgboost as xgb
from mlflow.models.signature import infer_signature
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)

# Columnas de identificación que NO son features (primeras 3 del df)
ID_COLS = ["p_codmes", "key_value"]
TARGET_COL = "target"

# Hiperparámetros del toy model (fiel al notebook)
DEFAULT_PARAMS: dict = {
    "eval_metric": "logloss",
    "use_label_encoder": False,
    "random_state": 42,
    "n_estimators": 100,
    "max_depth": 6,
    "learning_rate": 0.1,
}


def load_split(train_path: str, test_path: str, val_path: str) -> tuple:
    """Carga los tres splits generados por preprocessing.py."""
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    df_val = pd.read_csv(val_path)
    logger.info(
        "Splits cargados — train: %d | test: %d | val: %d",
        len(df_train), len(df_test), len(df_val),
    )
    return df_train, df_test, df_val


def _xy_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa features de target. Replica Cell 51 del notebook (iloc[:, 3:])."""
    drop_cols = [c for c in ID_COLS + [TARGET_COL] if c in df.columns]
    X = df.drop(columns=drop_cols)
    y = df[TARGET_COL]
    return X, y


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    """Calcula métricas de clasificación binaria."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "log_loss": log_loss(y_true, y_prob),
    }


def train_and_log(
    train_path: str,
    test_path: str,
    val_path: str,
    experiment_name: str = "cu_venta_preprocessing",
    model_name: str = "cu_venta_xgb",
    params: dict | None = None,
    data_version_info: dict | None = None,
    preprocessing_params: dict | None = None,
    mlflow_tracking_uri: str | None = None,
) -> str:
    """
    Entrena XGBClassifier y registra TODO en MLflow.

    Args:
        train_path:           CSV de entrenamiento (salida de preprocessing).
        test_path:            CSV de test.
        val_path:             CSV de validación.
        experiment_name:      Nombre del experimento MLflow.
        model_name:           Nombre en el MLflow Model Registry.
        params:               Hiperparámetros del modelo (overrides DEFAULT_PARAMS).
        data_version_info:    Metadata de S3 (bucket, key, version_id, etag).
        preprocessing_params: Parámetros usados en el preprocesamiento.
        mlflow_tracking_uri:  URI del servidor MLflow (None = usa MLFLOW_TRACKING_URI del entorno).

    Returns:
        run_id del experimento MLflow.
    """
    if mlflow_tracking_uri:
        mlflow.set_tracking_uri(mlflow_tracking_uri)

    mlflow.set_experiment(experiment_name)

    model_params = {**DEFAULT_PARAMS, **(params or {})}

    with mlflow.start_run() as run:
        run_id = run.info.run_id
        logger.info("MLflow run iniciado: %s", run_id)

        # --- Trazabilidad de datos ---
        if data_version_info:
            mlflow.set_tags({
                "data.s3_bucket": data_version_info.get("bucket", ""),
                "data.s3_key": data_version_info.get("key", ""),
                "data.s3_version_id": data_version_info.get("version_id", ""),
                "data.s3_etag": data_version_info.get("etag", ""),
            })

        # --- Parámetros de preprocesamiento ---
        if preprocessing_params:
            mlflow.log_params({
                f"prep.{k}": v
                for k, v in preprocessing_params.items()
                if not isinstance(v, (list, dict))
            })

        # --- Parámetros del modelo ---
        mlflow.log_params(model_params)

        # --- Carga y preparación de datos ---
        df_train, df_test, df_val = load_split(train_path, test_path, val_path)
        X_train, y_train = _xy_split(df_train)
        X_test, y_test = _xy_split(df_test)
        X_val, y_val = _xy_split(df_val)

        mlflow.log_params({
            "data.train_rows": len(df_train),
            "data.test_rows": len(df_test),
            "data.val_rows": len(df_val),
            "data.n_features": X_train.shape[1],
        })

        # --- Entrenamiento ---
        logger.info("Entrenando XGBClassifier...")
        model = xgb.XGBClassifier(**model_params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False,
        )

        # --- Evaluación en test ---
        y_pred_test = model.predict(X_test)
        y_prob_test = model.predict_proba(X_test)[:, 1]
        metrics_test = compute_metrics(y_test, y_pred_test, y_prob_test)
        mlflow.log_metrics({f"test.{k}": v for k, v in metrics_test.items()})

        # --- Evaluación en validación (población de monitoreo) ---
        y_pred_val = model.predict(X_val)
        y_prob_val = model.predict_proba(X_val)[:, 1]
        metrics_val = compute_metrics(y_val, y_pred_val, y_prob_val)
        mlflow.log_metrics({f"val.{k}": v for k, v in metrics_val.items()})

        logger.info("Métricas test  → AUC=%.4f | F1=%.4f | Acc=%.4f",
                    metrics_test["roc_auc"], metrics_test["f1"], metrics_test["accuracy"])
        logger.info("Métricas val   → AUC=%.4f | F1=%.4f | Acc=%.4f",
                    metrics_val["roc_auc"], metrics_val["f1"], metrics_val["accuracy"])

        # --- Importancia de variables (SHAP-free, nativa XGBoost) ---
        importance = pd.DataFrame({
            "feature": X_train.columns,
            "importance": model.feature_importances_,
        }).sort_values("importance", ascending=False)

        importance_path = "/tmp/feature_importance.csv"
        importance.to_csv(importance_path, index=False)
        mlflow.log_artifact(importance_path, artifact_path="feature_importance")

        # --- Monitoreo: PSI variables crudas, preprocesadas y deciles de score ---
        logger.info("Ejecutando monitoreo PSI...")
        try:
            from src.monitoring import run_monitoring
            run_monitoring(
                df_train_raw=df_train,       # procesado disponible; raw no se pasa por separado en CLI
                df_val_raw=df_val,
                df_train_processed=df_train,
                df_val_processed=df_val,
                y_train=y_train,
                y_val=y_val,
                train_scores=model.predict_proba(X_train)[:, 1],
                val_scores=y_prob_val,
                output_dir="/tmp/monitoring",
                mlflow_active=True,
            )
        except Exception as exc:
            logger.warning("Monitoreo PSI falló (no bloquea el pipeline): %s", exc)

        # --- Registro del modelo con firma ---
        signature = infer_signature(X_train, model.predict(X_train))
        mlflow.xgboost.log_model(
            model,
            artifact_path="model",
            signature=signature,
            registered_model_name=model_name,
        )

        logger.info("Modelo registrado en MLflow Model Registry: '%s'", model_name)

    return run_id


# ---------------------------------------------------------------------------
# Entry point CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entrenamiento XGBoost con tracking MLflow"
    )
    parser.add_argument("--train", required=True, help="CSV de entrenamiento")
    parser.add_argument("--test", required=True, help="CSV de test")
    parser.add_argument("--val", required=True, help="CSV de validación")
    parser.add_argument(
        "--experiment-name",
        default="cu_venta_preprocessing",
        help="Nombre del experimento MLflow",
    )
    parser.add_argument(
        "--model-name",
        default="cu_venta_xgb",
        help="Nombre en el MLflow Model Registry",
    )
    parser.add_argument(
        "--mlflow-uri",
        default=None,
        help="URI del servidor MLflow (default: usa MLFLOW_TRACKING_URI)",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_id = train_and_log(
        train_path=args.train,
        test_path=args.test,
        val_path=args.val,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        mlflow_tracking_uri=args.mlflow_uri,
    )
    logger.info("Pipeline de entrenamiento completado. Run ID: %s", run_id)


if __name__ == "__main__":
    main()
