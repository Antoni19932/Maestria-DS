"""
Preprocessing module - migración exacta del notebook 1. Preprocessing.ipynb.

Entry point:
    python -m src.preprocessing --input path/to/Data_CU_venta.csv --output-dir path/to/output

Produce tres archivos CSV:
    df_train.csv, df_test.csv, df_val.csv
con la misma lógica, mismo orden de pasos y mismos resultados que el notebook original.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constantes que replican literalmente los valores hard-codeados del notebook
# ---------------------------------------------------------------------------

NAN_THRESHOLD = 80  # porcentaje — columnas con más del 80 % de NaN se eliminan

# Columnas imputadas con 0 (Cell 13 del notebook)
COLS_FILL_ZERO: list[str] = [
    "flg_saltothip12m",
    "flg_saltotppe12m",
    "prm_pctsaltototrent12m",
    "prm_pctsaltotcaja12m",
    "ant_saltot24m",
    "ant_saltot12m",
    "min_difsaltottcr12m",
    "num_incrsaldispefe06m",
    "max_difent12m",
    "num_dismsalppecons06m",
    "beta_pctusotcr12m",
    "prm_pctusosaltottcr03m",
    "dsv_saltotppe03m",
    "prm_diasatrrdpn12m",
    "dsv_numentrdlintcr03m",
    "rat_disefepnm01",
    "prm_diasatrrdpn06m",
    "pct_usotcrm01",
    "dsv_numentrdlintcr06m",
    "beta_saltotppe12m",
    "prm_entrd03m",
    "ctd_entrdm01",
    "beta_saltotppe06m",
    "prm_diasatrrd03m",
    "prm_saltotrdpj03m",
    "prm_saltotrdpj12m",
    "dsv_diasatrrdpj12m",
    "max_pctsalimpago12m",
    "prm_diasatrrdpj03m",
    "ctd_campecstlv06m",
    "max_camptot06m",
    "min_camptot06m",
    "frc_camptot06m",
    "rec_camptot06m",
    "ctd_camptot06m",
    "prm_camptot06m",
    "max_campecs06m",
    "min_campecs06m",
    "frc_campecs06m",
    "rec_campecs06m",
    "ctd_campecs06m",
    "prm_campecs06m",
    "seg_un",
]

# Grupos de grp_riesgociiu que se remapean a 'grupo_11' (Cell 18)
RIESGO_REMAP_GROUPS: list[str] = [
    "grupo_2",
    "grupo_3",
    "grupo_9",
    "grupo_8",
    "grupo_1",
]

# Columnas categóricas a encodificar (Cell 36)
FEATURES_ENCODER: list[str] = [
    "grp_camptottlv06m",
    "grp_campecstlv06m",
    "grp_camptot06m",
    "grp_campecs06m",
    "region",
    "grp_riesgociiu",
    "ubigeo_buro",
]

# Tipos de datos explícitos (Cell 39 del notebook)
DTYPE_INT32: list[str] = [
    "target",
    "ctd_prod_rccsf_m01",
    "ctd_actrccsf_6m",
    "ctd_flgact_rccsf_m01",
    "flg_lintcrripsaga",
    "flg_svtcrsrcf",
    "flg_sdtcrripsaga",
    "flg_sttcrsrcf",
    "flg_svltcrsrcf",
    "max_camptottlv06m",
    "min_camptottlv06m",
    "frc_camptottlv06m",
    "rec_camptottlv06m",
    "grp_camptottlv06m",
    "ctd_camptottlv06m",
    "max_campecstlv06m",
    "min_campecstlv06m",
    "frc_campecstlv06m",
    "rec_campecstlv06m",
    "grp_campecstlv06m",
    "ctd_campecstlv06m",
    "max_camptot06m",
    "min_camptot06m",
    "frc_camptot06m",
    "rec_camptot06m",
    "grp_camptot06m",
    "ctd_camptot06m",
    "max_campecs06m",
    "min_campecs06m",
    "frc_campecs06m",
    "rec_campecs06m",
    "grp_campecs06m",
    "ctd_campecs06m",
]

DTYPE_FLOAT64: list[str] = [
    "monto",
    "prom_salvig_entprinc_pp_rccsf_03m",
    "max_usotcrrstsf06m",
    "max_usotcrrstsf03m",
    "prm_lintcribksf06m",
    "lin_tcribksf03m",
    "lin_tcribksf06m",
    "cre_salvig_pp_rccsf_m02",
    "prm_usotcrrstsf06m",
    "prm_lintcribksf03m",
    "prm_usotcrrstsf03m",
    "ratuso_tcrrstsf_m13",
    "promctdprodrccsf3m",
    "ratpct_saldopprcc_m13",
    "promctdprodrccsf6m",
    "sld_ep1ppeallsfm01",
    "prm_sldvigrstsf12m",
    "sldtot_tcrsrcf",
    "sldvig_tcrsrcf",
    "prm_camptottlv06m",
    "prm_campecstlv06m",
    "prm_camptot06m",
    "prm_campecs06m",
]

# Split parámetros (Cell 46)
VALIDATION_CODMES = 201912.0
TEST_SIZE = 0.30
RANDOM_STATE = 123


# ---------------------------------------------------------------------------
# Funciones de preprocesamiento (un paso = una función)
# ---------------------------------------------------------------------------


def load_data(data_path: str | Path) -> pd.DataFrame:
    """Lee el CSV de entrada."""
    df = pd.read_csv(data_path)
    logger.info("Datos cargados: %d filas × %d columnas", *df.shape)
    return df


def drop_high_nan_columns(df: pd.DataFrame, threshold: float = NAN_THRESHOLD) -> tuple[pd.DataFrame, list[str]]:
    """
    Elimina columnas con más del `threshold` % de valores nulos.
    Replicación de calculo_nan() del notebook (Cell 10).
    """
    cols_to_drop = []
    for col in df.columns:
        pct_nan = df[col].isna().sum() / len(df[col]) * 100
        if pct_nan > threshold:
            logger.info("  Eliminando columna '%s' (%.1f %% NaN)", col, pct_nan)
            cols_to_drop.append(col)
    df = df.drop(columns=cols_to_drop)
    logger.info("Columnas eliminadas por NaN > %d%%: %d", threshold, len(cols_to_drop))
    return df, cols_to_drop


def impute_zeros(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Imputa con 0 las columnas definidas en COLS_FILL_ZERO (Cell 13)."""
    if cols is None:
        cols = COLS_FILL_ZERO
    existing = [c for c in cols if c in df.columns]
    for col in existing:
        df[col] = df[col].fillna(0)
    return df


def impute_median_and_expert(df: pd.DataFrame) -> pd.DataFrame:
    """
    Imputación por mediana (edad) y criterio experto (ubigeo_buro, grp_riesgociiu).
    Cell 14 del notebook.
    """
    df["edad"] = df["edad"].fillna(df["edad"].median())
    df["ubigeo_buro"] = df["ubigeo_buro"].fillna("Otros")
    df["grp_riesgociiu"] = df["grp_riesgociiu"].fillna("grupo_0")
    return df


def remap_categorical_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reagrupación de categorías (Cells 18).
    - seg_un: valores 0 y 3 → 0
    - grp_riesgociiu: grupos específicos → 'grupo_11'
    """
    df["seg_un"] = pd.Series(
        np.where(df["seg_un"].isin([0, 3]), 0, df["seg_un"]),
        index=df.index,
    )
    df["grp_riesgociiu"] = pd.Series(
        np.where(
            df["grp_riesgociiu"].isin(RIESGO_REMAP_GROUPS),
            "grupo_11",
            df["grp_riesgociiu"],
        ),
        index=df.index,
    )
    return df


def encode_ubigeo_buro(df: pd.DataFrame) -> tuple[pd.DataFrame, LabelEncoder]:
    """
    LabelEncoding de ubigeo_buro con encoder independiente (Cell 27-28).
    Devuelve el encoder para permitir serialización / reproducibilidad.
    """
    enc = LabelEncoder()
    enc.fit(df["ubigeo_buro"])
    df["ubigeo_buro"] = enc.transform(df["ubigeo_buro"])
    return df, enc


def impute_other_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Imputa con 'Otro' las columnas categóricas restantes (Cells 32-35).
    Debe ejecutarse DESPUÉS de encode_ubigeo_buro para respetar el orden del notebook.
    """
    df["grp_camptot06m"] = df["grp_camptot06m"].fillna("Otro")
    df["grp_campecs06m"] = df["grp_campecs06m"].fillna("Otro")
    df["region"] = df["region"].fillna("Otro")
    df["grp_riesgociiu"] = df["grp_riesgociiu"].fillna("Otro")
    return df


def encode_categorical_features(
    df: pd.DataFrame,
    features: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    """
    LabelEncoding de todas las features categóricas (Cell 36).
    Incluye ubigeo_buro (re-encoding no-op sobre valores ya numéricos).
    Devuelve encoders para serialización.
    """
    if features is None:
        features = FEATURES_ENCODER
    encoders: dict[str, LabelEncoder] = {}
    for col in features:
        if col not in df.columns:
            logger.warning("Columna '%s' no encontrada para encoding, se omite.", col)
            continue
        enc = LabelEncoder()
        enc.fit(df[col])
        df[col] = enc.transform(df[col])
        encoders[col] = enc
    return df, encoders


def cast_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Asignación explícita de tipos de datos (Cells 39-41).
    Garantiza reproducibilidad en downstream (serialización, modelos).
    """
    for col in DTYPE_INT32:
        if col in df.columns:
            df[col] = df[col].astype("int32")
    for col in DTYPE_FLOAT64:
        if col in df.columns:
            df[col] = df[col].astype("float64")
    return df


def split_data(
    df: pd.DataFrame,
    val_codmes: float = VALIDATION_CODMES,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Separación en conjuntos de entrenamiento, prueba y validación (Cells 45-46).
    - val:   p_codmes == 201912
    - train: 70 % del resto (seed=123)
    - test:  30 % del resto (seed=123)
    """
    df_val = df[df["p_codmes"] == val_codmes].copy()
    df_main = df[df["p_codmes"] != val_codmes].copy()
    df_train, df_test = train_test_split(
        df_main, test_size=test_size, random_state=random_state
    )
    logger.info(
        "Split — train: %d | test: %d | val: %d",
        len(df_train),
        len(df_test),
        len(df_val),
    )
    return df_train, df_test, df_val


# ---------------------------------------------------------------------------
# Pipeline completo
# ---------------------------------------------------------------------------


def run_preprocessing(
    data_path: str | Path,
    nan_threshold: float = NAN_THRESHOLD,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """
    Ejecuta el pipeline de preprocesamiento completo en el mismo orden que el notebook.

    Returns:
        (df_train, df_test, df_val, metadata)
        donde metadata contiene encoders y columnas eliminadas para trazabilidad.
    """
    df = load_data(data_path)

    # 1. Limpieza: eliminar columnas con exceso de NaN
    df, dropped_cols = drop_high_nan_columns(df, threshold=nan_threshold)

    # 2. Imputación con cero
    df = impute_zeros(df)

    # 3. Imputación por mediana y criterio experto
    df = impute_median_and_expert(df)

    # 4. Reagrupación de categorías
    df = remap_categorical_values(df)

    # 5. Encoding de ubigeo_buro (encoder independiente)
    df, enc_ubigeo = encode_ubigeo_buro(df)

    # 6. Imputación de categóricas restantes con 'Otro'
    df = impute_other_categoricals(df)

    # 7. Encoding de todas las features categóricas (incluye ubigeo_buro, no-op)
    df, encoders = encode_categorical_features(df)

    # 8. Asignación de tipos de datos
    df = cast_dtypes(df)

    # 9. Split
    df_train, df_test, df_val = split_data(df)

    metadata = {
        "dropped_columns": dropped_cols,
        "enc_ubigeo_buro": enc_ubigeo,
        "encoders": encoders,
        "nan_threshold": nan_threshold,
        "val_codmes": VALIDATION_CODMES,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "shapes": {
            "train": df_train.shape,
            "test": df_test.shape,
            "val": df_val.shape,
        },
    }

    return df_train, df_test, df_val, metadata


# ---------------------------------------------------------------------------
# Entry point CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocessing pipeline — migración del notebook 1. Preprocessing.ipynb"
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Ruta al CSV de entrada (Data_CU_venta.csv)",
    )
    parser.add_argument(
        "--output-dir",
        default="data/processed",
        help="Directorio donde se guardan df_train.csv, df_test.csv y df_val.csv",
    )
    parser.add_argument(
        "--nan-threshold",
        type=float,
        default=NAN_THRESHOLD,
        help="Umbral de NaN (%%) para eliminar columnas (default: 80)",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df_train, df_test, df_val, metadata = run_preprocessing(
        data_path=args.input,
        nan_threshold=args.nan_threshold,
    )

    train_path = output_dir / "df_train.csv"
    test_path = output_dir / "df_test.csv"
    val_path = output_dir / "df_val.csv"

    df_train.to_csv(train_path, index=False)
    df_test.to_csv(test_path, index=False)
    df_val.to_csv(val_path, index=False)

    logger.info("Archivos guardados en '%s'", output_dir)
    logger.info("  df_train → %s  (%d filas)", train_path.name, len(df_train))
    logger.info("  df_test  → %s  (%d filas)", test_path.name, len(df_test))
    logger.info("  df_val   → %s  (%d filas)", val_path.name, len(df_val))
    logger.info("Columnas eliminadas por NaN: %s", metadata["dropped_columns"])


if __name__ == "__main__":
    main()
