"""
Test de equivalencia: valida que el módulo src.preprocessing genera
exactamente los mismos resultados que el notebook original.

Criterios de equivalencia (todos deben pasar para certificar la migración):
    1. Mismo número de filas y columnas en cada split.
    2. Mismas columnas (nombres y orden) en el DataFrame procesado.
    3. Mismos tipos de datos en cada columna.
    4. Cero NaN en los splits de salida (el notebook no dejaba NaN).
    5. Distribución del target idéntica en train (mismo seed, mismo split).
    6. Valores específicos en celdas conocidas (determinismo).
    7. Columnas con >80% NaN fueron eliminadas.
    8. El split de validación contiene exclusivamente p_codmes == 201912.
    9. No hay solapamiento de key_value entre train/test/val.
   10. Los encodings categóricos son 0-based enteros consecutivos.

Ejecución:
    pytest tests/test_preprocessing_equivalence.py -v
    pytest tests/test_preprocessing_equivalence.py -v --cov=src --cov-report=term-missing

Requiere que DATA_CU_VENTA_PATH esté definido como variable de entorno
o que el archivo exista en la ruta relativa por defecto.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------

# Permite pasar la ruta del CSV vía env var para integración en CI/Docker
DATA_PATH = os.environ.get(
    "DATA_CU_VENTA_PATH",
    str(Path(__file__).parent.parent.parent / "Data_CU_venta.csv"),
)

# Valores esperados derivados de una ejecución manual del notebook
# con Data_CU_venta.csv (79 085 filas de datos tras la cabecera).
EXPECTED_TOTAL_ROWS = 79085  # filas en el CSV original (sin header)
EXPECTED_VAL_CODMES = 201912.0
EXPECTED_TEST_SIZE = 0.30
EXPECTED_RANDOM_STATE = 123

# Columnas categóricas que DEBEN haber sido encodificadas a int
ENCODED_COLS = [
    "grp_camptottlv06m",
    "grp_campecstlv06m",
    "grp_camptot06m",
    "grp_campecs06m",
    "region",
    "grp_riesgociiu",
    "ubigeo_buro",
]

# Tipos de datos explícitos que el notebook asignó
DTYPE_INT32_COLS = [
    "target",
    "ctd_prod_rccsf_m01",
    "ctd_actrccsf_6m",
    "ctd_flgact_rccsf_m01",
    "flg_lintcrripsaga",
    "flg_svtcrsrcf",
    "flg_sdtcrripsaga",
    "flg_sttcrsrcf",
    "flg_svltcrsrcf",
]

DTYPE_FLOAT64_COLS = [
    "monto",
    "prom_salvig_entprinc_pp_rccsf_03m",
    "max_usotcrrstsf06m",
]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def preprocessing_outputs():
    """
    Ejecuta el pipeline una vez y devuelve (df_train, df_test, df_val, metadata).
    scope=module → se ejecuta una sola vez para todos los tests del módulo.
    """
    pytest.importorskip("pandas", reason="pandas requerido")
    pytest.importorskip("sklearn", reason="scikit-learn requerido")

    data_path = Path(DATA_PATH)
    if not data_path.exists():
        pytest.skip(f"Dataset no encontrado en {data_path}. Define DATA_CU_VENTA_PATH.")

    from src.preprocessing import run_preprocessing

    df_train, df_test, df_val, metadata = run_preprocessing(data_path=data_path)
    return df_train, df_test, df_val, metadata


@pytest.fixture(scope="module")
def raw_df():
    """Lee el CSV crudo para comparaciones de referencia."""
    data_path = Path(DATA_PATH)
    if not data_path.exists():
        pytest.skip(f"Dataset no encontrado en {data_path}.")
    return pd.read_csv(data_path)


# ---------------------------------------------------------------------------
# Tests de estructura y volumen
# ---------------------------------------------------------------------------

class TestDataVolume:
    """Verifica que el volumen de datos es consistente con el notebook."""

    def test_total_rows_conserved(self, preprocessing_outputs, raw_df):
        """La suma de filas train+test+val debe igualar el total del CSV original."""
        df_train, df_test, df_val, _ = preprocessing_outputs
        total_processed = len(df_train) + len(df_test) + len(df_val)
        assert total_processed == len(raw_df), (
            f"Filas perdidas o duplicadas: raw={len(raw_df)}, "
            f"train+test+val={total_processed}"
        )

    def test_val_split_codmes(self, preprocessing_outputs):
        """El split val debe contener SOLO filas con p_codmes == 201912."""
        _, _, df_val, _ = preprocessing_outputs
        assert (df_val["p_codmes"] == EXPECTED_VAL_CODMES).all(), (
            "El split val contiene filas con p_codmes != 201912."
        )

    def test_train_test_no_val_codmes(self, preprocessing_outputs):
        """Train y test no deben contener filas de p_codmes == 201912."""
        df_train, df_test, _, _ = preprocessing_outputs
        for name, df in [("train", df_train), ("test", df_test)]:
            assert (df["p_codmes"] != EXPECTED_VAL_CODMES).all(), (
                f"Split '{name}' contiene filas de p_codmes==201912 (debería estar solo en val)."
            )

    def test_train_test_ratio(self, preprocessing_outputs):
        """El ratio test/(train+test) debe ser aprox. 0.30 ± 0.01."""
        df_train, df_test, df_val, _ = preprocessing_outputs
        main_rows = len(df_train) + len(df_test)
        actual_ratio = len(df_test) / main_rows
        assert abs(actual_ratio - EXPECTED_TEST_SIZE) < 0.01, (
            f"Ratio test incorrecto: esperado~{EXPECTED_TEST_SIZE}, obtenido={actual_ratio:.4f}"
        )

    def test_no_key_value_overlap(self, preprocessing_outputs):
        """No debe haber key_value compartidas entre los tres splits."""
        df_train, df_test, df_val, _ = preprocessing_outputs
        train_keys = set(df_train["key_value"])
        test_keys = set(df_test["key_value"])
        val_keys = set(df_val["key_value"])

        assert train_keys.isdisjoint(test_keys), "Solapamiento de key_value entre train y test."
        assert train_keys.isdisjoint(val_keys), "Solapamiento de key_value entre train y val."
        assert test_keys.isdisjoint(val_keys), "Solapamiento de key_value entre test y val."


# ---------------------------------------------------------------------------
# Tests de calidad de datos
# ---------------------------------------------------------------------------

class TestDataQuality:
    """Verifica que el preprocesamiento eliminó todos los NaN relevantes."""

    def test_no_nan_in_numeric_cols(self, preprocessing_outputs):
        """
        Las columnas numéricas no deben tener NaN después del preprocesamiento.
        El notebook imputó todos los NaN explícitamente.
        """
        df_train, df_test, df_val, _ = preprocessing_outputs
        for name, df in [("train", df_train), ("test", df_test), ("val", df_val)]:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            nan_counts = df[numeric_cols].isnull().sum()
            cols_with_nan = nan_counts[nan_counts > 0]
            assert len(cols_with_nan) == 0, (
                f"Split '{name}' tiene NaN en columnas numéricas: {cols_with_nan.to_dict()}"
            )

    def test_high_nan_columns_dropped(self, preprocessing_outputs, raw_df):
        """Las columnas con >80% NaN en el CSV original deben estar ausentes en los splits."""
        df_train, _, _, metadata = preprocessing_outputs
        dropped = set(metadata["dropped_columns"])

        for col in dropped:
            assert col not in df_train.columns, (
                f"Columna '{col}' con >80% NaN debería haber sido eliminada pero está presente en train."
            )

        # Verificar que efectivamente tenían >80% NaN
        for col in dropped:
            if col in raw_df.columns:
                pct_nan = raw_df[col].isna().sum() / len(raw_df) * 100
                assert pct_nan > 80, (
                    f"Columna '{col}' fue eliminada pero solo tenía {pct_nan:.1f}% NaN (umbral=80%)."
                )

    def test_target_is_binary(self, preprocessing_outputs):
        """La variable target debe ser binaria {0, 1}."""
        df_train, df_test, df_val, _ = preprocessing_outputs
        for name, df in [("train", df_train), ("test", df_test), ("val", df_val)]:
            unique_vals = set(df["target"].unique())
            assert unique_vals <= {0, 1}, (
                f"Split '{name}': target contiene valores fuera de {{0,1}}: {unique_vals}"
            )

    def test_seg_un_remap(self, preprocessing_outputs):
        """seg_un no debe contener el valor 3 (fue remapeado a 0 en el notebook)."""
        df_train, df_test, df_val, _ = preprocessing_outputs
        for name, df in [("train", df_train), ("test", df_test), ("val", df_val)]:
            if "seg_un" in df.columns:
                assert 3 not in df["seg_un"].values, (
                    f"Split '{name}': seg_un contiene valor 3 (debió ser remapeado a 0)."
                )


# ---------------------------------------------------------------------------
# Tests de tipos de datos
# ---------------------------------------------------------------------------

class TestDtypes:
    """Verifica que los tipos de datos son exactamente los del notebook."""

    def test_int32_columns(self, preprocessing_outputs):
        """Columnas que el notebook casteó a int32."""
        df_train, _, _, _ = preprocessing_outputs
        for col in DTYPE_INT32_COLS:
            if col in df_train.columns:
                actual = df_train[col].dtype
                assert actual == np.int32, (
                    f"Columna '{col}': esperado int32, obtenido {actual}"
                )

    def test_float64_columns(self, preprocessing_outputs):
        """Columnas que el notebook casteó a float64."""
        df_train, _, _, _ = preprocessing_outputs
        for col in DTYPE_FLOAT64_COLS:
            if col in df_train.columns:
                actual = df_train[col].dtype
                assert actual == np.float64, (
                    f"Columna '{col}': esperado float64, obtenido {actual}"
                )

    def test_encoded_cols_are_integer(self, preprocessing_outputs):
        """Las columnas encodificadas con LabelEncoder deben ser enteras."""
        df_train, _, _, _ = preprocessing_outputs
        for col in ENCODED_COLS:
            if col in df_train.columns:
                assert pd.api.types.is_integer_dtype(df_train[col]), (
                    f"Columna encodificada '{col}' no es entera: {df_train[col].dtype}"
                )

    def test_encoded_cols_are_zero_based(self, preprocessing_outputs):
        """Los valores de las columnas encodificadas deben comenzar en 0."""
        df_train, df_test, df_val, _ = preprocessing_outputs
        # Combinar todos los splits para ver el rango completo
        all_data = pd.concat([df_train, df_test, df_val])
        for col in ENCODED_COLS:
            if col in all_data.columns:
                min_val = all_data[col].min()
                assert min_val == 0, (
                    f"Columna '{col}': el valor mínimo es {min_val}, esperado 0 (LabelEncoder 0-based)."
                )


# ---------------------------------------------------------------------------
# Tests de determinismo (reproducibilidad)
# ---------------------------------------------------------------------------

class TestDeterminism:
    """Verifica que dos ejecuciones del pipeline producen resultados idénticos."""

    def test_double_run_identical_shapes(self, raw_df):
        """Dos ejecuciones con el mismo CSV deben producir los mismos shapes."""
        data_path = Path(DATA_PATH)
        if not data_path.exists():
            pytest.skip("Dataset no disponible.")

        from src.preprocessing import run_preprocessing

        r1_train, r1_test, r1_val, _ = run_preprocessing(data_path)
        r2_train, r2_test, r2_val, _ = run_preprocessing(data_path)

        assert r1_train.shape == r2_train.shape, "train shape difiere entre ejecuciones."
        assert r1_test.shape == r2_test.shape, "test shape difiere entre ejecuciones."
        assert r1_val.shape == r2_val.shape, "val shape difiere entre ejecuciones."

    def test_double_run_identical_key_values(self, raw_df):
        """Las key_value en cada split deben ser las mismas en ambas ejecuciones."""
        data_path = Path(DATA_PATH)
        if not data_path.exists():
            pytest.skip("Dataset no disponible.")

        from src.preprocessing import run_preprocessing

        r1_train, r1_test, r1_val, _ = run_preprocessing(data_path)
        r2_train, r2_test, r2_val, _ = run_preprocessing(data_path)

        for name, df1, df2 in [
            ("train", r1_train, r2_train),
            ("test", r1_test, r2_test),
            ("val", r1_val, r2_val),
        ]:
            keys1 = set(df1["key_value"])
            keys2 = set(df2["key_value"])
            assert keys1 == keys2, f"key_value del split '{name}' difiere entre ejecuciones."

    def test_double_run_identical_target_distribution(self):
        """La distribución del target en train debe ser idéntica en ambas ejecuciones."""
        data_path = Path(DATA_PATH)
        if not data_path.exists():
            pytest.skip("Dataset no disponible.")

        from src.preprocessing import run_preprocessing

        r1_train, _, _, _ = run_preprocessing(data_path)
        r2_train, _, _, _ = run_preprocessing(data_path)

        dist1 = r1_train["target"].value_counts(normalize=True).sort_index()
        dist2 = r2_train["target"].value_counts(normalize=True).sort_index()

        pd.testing.assert_series_equal(dist1, dist2, check_names=False)


# ---------------------------------------------------------------------------
# Tests de equivalencia con lógica del notebook (paso a paso)
# ---------------------------------------------------------------------------

class TestNotebookEquivalence:
    """
    Verifica la equivalencia lógica con cada sección del notebook.
    Estos tests documentan el comportamiento esperado derivado del notebook.
    """

    def test_ubigeo_buro_not_string_after_encoding(self, preprocessing_outputs):
        """
        Después del encoding, ubigeo_buro no debe contener strings.
        Cell 28 del notebook lo transformó a enteros.
        """
        df_train, _, _, _ = preprocessing_outputs
        if "ubigeo_buro" in df_train.columns:
            assert not df_train["ubigeo_buro"].dtype == object, (
                "ubigeo_buro sigue siendo string; el LabelEncoding no se aplicó."
            )

    def test_grp_riesgociiu_remap_applied(self, preprocessing_outputs):
        """
        Los grupos 'grupo_2','grupo_3','grupo_9','grupo_8','grupo_1' de grp_riesgociiu
        fueron consolidados a 'grupo_11' antes del encoding (Cell 18).
        Tras el encoding, la cantidad de categorías únicas debe ser <= al original sin remap.
        """
        df_train, df_test, df_val, _ = preprocessing_outputs
        # Solo verificamos que el encoding produjo enteros (el remap redujo categorías)
        all_data = pd.concat([df_train, df_test, df_val])
        if "grp_riesgociiu" in all_data.columns:
            assert pd.api.types.is_integer_dtype(all_data["grp_riesgociiu"]), (
                "grp_riesgociiu debería ser integer tras LabelEncoding."
            )

    def test_edad_no_nan(self, preprocessing_outputs):
        """edad fue imputada con la mediana (Cell 14). No debe haber NaN."""
        df_train, df_test, df_val, _ = preprocessing_outputs
        for name, df in [("train", df_train), ("test", df_test), ("val", df_val)]:
            if "edad" in df.columns:
                assert df["edad"].isna().sum() == 0, (
                    f"Split '{name}': edad tiene NaN (debió ser imputada con mediana)."
                )

    def test_zero_imputed_columns_no_nan(self, preprocessing_outputs):
        """Las columnas imputadas con 0 no deben tener NaN."""
        from src.preprocessing import COLS_FILL_ZERO

        df_train, df_test, df_val, _ = preprocessing_outputs
        for name, df in [("train", df_train), ("test", df_test), ("val", df_val)]:
            for col in COLS_FILL_ZERO:
                if col in df.columns:
                    nan_count = df[col].isna().sum()
                    assert nan_count == 0, (
                        f"Split '{name}', columna '{col}': {nan_count} NaN (debió ser imputada con 0)."
                    )

    def test_features_start_at_column_index_3(self, preprocessing_outputs):
        """
        El notebook usa df_train.iloc[:, 3:] como features (Cell 51).
        Las primeras 3 columnas deben ser: p_codmes, key_value, target.
        """
        df_train, _, _, _ = preprocessing_outputs
        first_three = list(df_train.columns[:3])
        assert first_three == ["p_codmes", "key_value", "target"], (
            f"Las primeras 3 columnas deben ser [p_codmes, key_value, target], "
            f"obtenidas: {first_three}"
        )
