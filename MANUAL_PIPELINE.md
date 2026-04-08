# Manual de Operación — Pipeline ML CU Venta

Pipeline industrializado de Machine Learning sobre el dataset `Data_CU_venta.csv`.  
Orquestado con **Apache Airflow 2.9.1**, rastreado con **MLflow 2.13.2**, almacenado en **MinIO** (S3-compatible), todo contenedorizado con **Docker Compose**.

---

## Índice

1. [Arquitectura del sistema](#1-arquitectura-del-sistema)
2. [Requisitos previos](#2-requisitos-previos)
3. [Estructura del proyecto](#3-estructura-del-proyecto)
4. [Primera ejecución (setup inicial)](#4-primera-ejecución-setup-inicial)
5. [Levantar los servicios](#5-levantar-los-servicios)
6. [Cargar el dato en MinIO](#6-cargar-el-dato-en-minio)
7. [Configurar Variables en Airflow](#7-configurar-variables-en-airflow)
8. [Ejecutar el pipeline](#8-ejecutar-el-pipeline)
9. [Monitorear la ejecución](#9-monitorear-la-ejecución)
10. [Revisar resultados en MLflow](#10-revisar-resultados-en-mlflow)
11. [Ejecuciones subsecuentes](#11-ejecuciones-subsecuentes)
12. [Solución de problemas comunes](#12-solución-de-problemas-comunes)
13. [Apagar los servicios](#13-apagar-los-servicios)

---

## 1. Arquitectura del sistema

```
Data_CU_venta.csv
       │
       ▼
┌─────────────┐    descarga     ┌──────────────┐
│    MinIO    │ ◄────────────── │   Airflow    │
│  (S3 local) │                 │  Scheduler   │
│ puerto 9001 │                 │  puerto 8080 │
└─────────────┘                 └──────┬───────┘
                                       │ orquesta
                    ┌──────────────────┼──────────────────┐
                    ▼                  ▼                   ▼
               [ingest]          [preprocess]           [train]
               Descarga CSV      Limpia datos           XGBoost
               con versión S3    Splits train/          + MLflow
                                 test/val               registro
                                       │
                    ┌──────────────────┼──────────────────┐
                    ▼                  ▼                   ▼
           [validate_outputs]      [monitor]        [register_model]
           Verifica schemas        PSI variables    Promueve modelo
           y filas no vacías       AUC / Recall     a Staging
                                   deciles score

┌─────────────┐
│   MLflow    │  ← recibe experimentos, métricas, artefactos y modelos
│ puerto 5000 │
└─────────────┘

┌─────────────┐
│  PostgreSQL │  ← metadatos de Airflow y MLflow
│ puerto 5432 │
└─────────────┘
```

**Flujo de datos:**
`CSV en MinIO` → `ingest` → `preprocess (train/test/val)` → `validate` → `train XGBoost` → `monitor PSI` → `modelo en Staging`

---

## 2. Requisitos previos

### Software obligatorio

| Software | Versión mínima | Descarga |
|----------|---------------|----------|
| Docker Desktop | 4.x | https://www.docker.com/products/docker-desktop/ |
| 8 GB RAM disponibles | — | — |
| 10 GB disco libre | — | — |

### Verificar instalación

Abre una terminal (PowerShell o CMD) y ejecuta:

```powershell
docker --version
# Debe mostrar: Docker version 29.x.x o superior

docker compose version
# Debe mostrar: Docker Compose version v2.x.x
```

Si Docker Desktop no está iniciado, ábrelo desde el menú de inicio y espera a que el ícono de la ballena en la barra de tareas quede estático (sin animación).

---

## 3. Estructura del proyecto

```
Desktop/
├── Data_CU_venta.csv              ← Dataset original (79,085 filas)
└── Versionamiento/
    └── ml-pipeline/
        ├── .env                   ← Variables de entorno (NO commitear)
        ├── .env.example           ← Plantilla del .env
        ├── .gitignore
        ├── docker-compose.yml     ← Definición de todos los servicios
        ├── Dockerfile             ← Imagen de Airflow personalizada
        ├── requirements.txt       ← Dependencias Python del pipeline
        ├── config/
        │   └── config.yaml        ← Configuración centralizada
        ├── dags/
        │   └── ml_pipeline_dag.py ← DAG de Airflow (orquestación)
        ├── src/
        │   ├── __init__.py
        │   ├── ingestion.py       ← Descarga/subida de datos desde S3/MinIO
        │   ├── preprocessing.py   ← Limpieza y transformación de datos
        │   ├── training.py        ← Entrenamiento XGBoost + logging MLflow
        │   └── monitoring.py      ← PSI, AUC, Recall por decil
        └── tests/
            └── test_preprocessing_equivalence.py
```

---

## 4. Primera ejecución (setup inicial)

### 4.1 Crear el archivo `.env`

El archivo `.env` contiene las claves de acceso y configuración. Solo se crea **una vez**.

Abre PowerShell y ejecuta:

```powershell
cd C:\Users\<tu_usuario>\Desktop\Versionamiento\ml-pipeline

# Copiar la plantilla
copy .env.example .env
```

Luego abre `.env` con cualquier editor de texto. Verás estas líneas que necesitan valores generados:

```
AIRFLOW_FERNET_KEY=YOUR_FERNET_KEY_HERE
AIRFLOW_SECRET_KEY=YOUR_SECRET_KEY_HERE
```

**Generar las claves** — ejecuta en PowerShell:

```powershell
# Genera AIRFLOW_FERNET_KEY (clave de encriptación para credenciales de Airflow)
openssl rand -base64 32
# Ejemplo de salida: kXq+6kaTmsUmLehWA33q13o1qA10kqdR84txBE7yvN4=

# Genera AIRFLOW_SECRET_KEY (clave de sesión del webserver de Airflow)
openssl rand -hex 32
# Ejemplo de salida: 5ff20b5f58dcf5355b4ad4731bbd066679d29f3b985b294170c301aeb66a6e19
```

Pega los valores generados en `.env`. El archivo final debe verse así:

```env
AWS_ACCESS_KEY_ID=minioadmin
AWS_SECRET_ACCESS_KEY=minioadmin
AWS_DEFAULT_REGION=us-east-1
MLFLOW_S3_ENDPOINT_URL=http://minio:9000
S3_BUCKET_RAW=cu-venta-raw
S3_BUCKET_PROCESSED=cu-venta-processed
S3_KEY_RAW=raw/Data_CU_venta.csv
MLFLOW_ARTIFACT_BUCKET=mlflow-artifacts
MLFLOW_TRACKING_URI=http://mlflow:5000
MLFLOW_EXPERIMENT_NAME=cu_venta_preprocessing
MLFLOW_MODEL_NAME=cu_venta_xgb
AIRFLOW_FERNET_KEY=<valor_generado>
AIRFLOW_SECRET_KEY=<valor_generado>
DATA_CU_VENTA_PATH=../Data_CU_venta.csv
```

> **Importante:** Nunca subas este archivo a Git. Ya está excluido por `.gitignore`.

### 4.2 Crear la base de datos de MLflow en PostgreSQL

Esta operación solo se hace **una vez**, después del primer `docker compose up`:

```powershell
# Desde la carpeta ml-pipeline, después de que postgres esté corriendo:
docker compose exec postgres psql -U airflow -c "CREATE DATABASE mlflow;"
```

---

## 5. Levantar los servicios

Desde PowerShell, navega a la carpeta del proyecto y levanta todo:

```powershell
cd C:\Users\<tu_usuario>\Desktop\Versionamiento\ml-pipeline

docker compose up --build -d
```

**La primera vez** tarda 5-10 minutos porque:
- Descarga las imágenes base (postgres, minio, python, airflow)
- Compila la imagen personalizada de Airflow (instala numpy, pandas, xgboost, mlflow, etc.)
- Inicializa la base de datos de Airflow (`airflow db migrate`)
- Crea el usuario administrador de Airflow

**Las veces siguientes** (sin `--build`) tarda menos de 1 minuto.

### Verificar que todos los servicios están corriendo

```powershell
docker compose ps
```

Debes ver todos los contenedores con `Up` o `(healthy)`:

```
NAME                              STATUS
ml-pipeline-postgres-1            Up (healthy)
ml-pipeline-minio-1               Up (healthy)
ml-pipeline-mlflow-1              Up
ml-pipeline-airflow-web-1         Up (healthy)
ml-pipeline-airflow-scheduler-1   Up
```

> Si algún servicio no aparece o está en `Exit`, revisa la sección [Solución de problemas](#12-solución-de-problemas-comunes).

### Crear la base de datos MLflow (solo primera vez)

Si es la primera vez que levantas el stack, ejecuta:

```powershell
docker compose exec postgres psql -U airflow -c "CREATE DATABASE mlflow;"
```

Luego reinicia el servicio MLflow para que se conecte:

```powershell
docker compose restart mlflow
```

Espera ~2 minutos y verifica que MLflow esté respondiendo:

```powershell
docker compose exec airflow-scheduler bash -c "curl -sf http://mlflow:5000/health && echo OK"
# Debe mostrar: OKMLFLOW_OK  (o simplemente OK)
```

---

## 6. Cargar el dato en MinIO

El CSV debe subirse al bucket de MinIO **antes de ejecutar el pipeline**.  
Solo es necesario hacerlo **una vez** (o cuando el dato cambie).

```powershell
cd C:\Users\<tu_usuario>\Desktop\Versionamiento\ml-pipeline

docker run --rm `
  --network ml-pipeline_ml-network `
  -v "C:\Users\<tu_usuario>\Desktop\Versionamiento\Data_CU_venta.csv:/tmp/Data_CU_venta.csv" `
  --entrypoint /bin/sh `
  minio/mc:latest -c `
  "mc alias set local http://minio:9000 minioadmin minioadmin && mc cp /tmp/Data_CU_venta.csv local/cu-venta-raw/raw/Data_CU_venta.csv"
```

Salida esperada:
```
Added `local` successfully.
`/tmp/Data_CU_venta.csv` -> `local/cu-venta-raw/raw/Data_CU_venta.csv`
┌───────────┬─────────────┬──────────┬──────────────┐
│ Total     │ Transferred │ Duration │ Speed        │
│ 52.00 MiB │ 52.00 MiB   │ 00m00s   │ 139 MiB/s    │
└───────────┴─────────────┴──────────┴──────────────┘
```

### Verificar en la UI de MinIO

Abre en el navegador: **http://localhost:9001**  
- Usuario: `minioadmin`  
- Contraseña: `minioadmin`  

Navega a `cu-venta-raw` → `raw` → debe aparecer `Data_CU_venta.csv`.

---

## 7. Configurar Variables en Airflow

Las variables de Airflow le indican al pipeline dónde están los datos y cómo conectarse a MLflow.  
Solo se configuran **una vez**.

### Opción A — Por línea de comandos (recomendado)

```powershell
cd C:\Users\<tu_usuario>\Desktop\Versionamiento\ml-pipeline

docker compose exec airflow-scheduler bash -c "
  airflow variables set S3_BUCKET_RAW cu-venta-raw &&
  airflow variables set S3_KEY_RAW raw/Data_CU_venta.csv &&
  airflow variables set S3_BUCKET_PROCESSED cu-venta-processed &&
  airflow variables set MLFLOW_TRACKING_URI http://mlflow:5000 &&
  airflow variables set MLFLOW_EXPERIMENT_NAME cu_venta_preprocessing &&
  airflow variables set MLFLOW_MODEL_NAME cu_venta_xgb &&
  echo 'Variables configuradas OK'
"
```

### Opción B — Por la UI de Airflow

1. Abre **http://localhost:8080** (admin / admin)
2. Menú superior: **Admin → Variables**
3. Clic en **+ Add a new record**
4. Agrega cada variable:

| Key | Value |
|-----|-------|
| `S3_BUCKET_RAW` | `cu-venta-raw` |
| `S3_KEY_RAW` | `raw/Data_CU_venta.csv` |
| `S3_BUCKET_PROCESSED` | `cu-venta-processed` |
| `MLFLOW_TRACKING_URI` | `http://mlflow:5000` |
| `MLFLOW_EXPERIMENT_NAME` | `cu_venta_preprocessing` |
| `MLFLOW_MODEL_NAME` | `cu_venta_xgb` |

---

## 8. Ejecutar el pipeline

### Opción A — Por línea de comandos

```powershell
cd C:\Users\<tu_usuario>\Desktop\Versionamiento\ml-pipeline

# Activar el DAG (está pausado por defecto al crearse)
docker compose exec airflow-scheduler bash -c "airflow dags unpause cu_venta_ml_pipeline"

# Disparar ejecución manual
docker compose exec airflow-scheduler bash -c "airflow dags trigger cu_venta_ml_pipeline"
```

### Opción B — Por la UI de Airflow

1. Abre **http://localhost:8080**
2. En la lista de DAGs busca `cu_venta_ml_pipeline`
3. Si el toggle de la izquierda está en azul (pausado), haz clic para activarlo
4. Haz clic en el botón ▶ (Trigger DAG) a la derecha
5. Confirma en el modal que aparece

### Duración esperada

| Tarea | Duración aprox. |
|-------|----------------|
| ingest | ~1 segundo |
| preprocess | ~4 segundos |
| validate_outputs | ~1 segundo |
| train | ~30 segundos |
| monitor | ~3 segundos |
| register_model | ~1 segundo |
| **Total** | **~40 segundos** |

---

## 9. Monitorear la ejecución

### Por línea de comandos

```powershell
cd C:\Users\<tu_usuario>\Desktop\Versionamiento\ml-pipeline

# Ver el estado de la última ejecución
docker compose exec airflow-scheduler bash -c "airflow dags list-runs -d cu_venta_ml_pipeline --no-backfill 2>/dev/null | head -5"
```

Toma el `execution_date` del run más reciente (ej: `2026-04-07T16:11:59+00:00`) y consulta las tareas:

```powershell
docker compose exec airflow-scheduler bash -c "airflow tasks states-for-dag-run cu_venta_ml_pipeline '2026-04-07T16:11:59+00:00' 2>/dev/null"
```

Salida esperada cuando todo termina bien:

```
task_id          | state
=================+=======
ingest           | success
preprocess       | success
validate_outputs | success
train            | success
monitor          | success
register_model   | success
```

### Por la UI de Airflow (http://localhost:8080)

1. Clic en `cu_venta_ml_pipeline`
2. Clic en el run más reciente (círculo verde o en ejecución)
3. El grafo muestra cada tarea en color:
   - **Verde** = exitosa
   - **Amarillo** = corriendo
   - **Rojo** = fallida
4. Clic en cualquier tarea → **Log** para ver el detalle

---

## 10. Revisar resultados en MLflow

### UI de MLflow (http://localhost:5000)

1. Abre **http://localhost:5000**
2. Clic en el experimento `cu_venta_preprocessing`
3. Clic en el run más reciente
4. Verás:

**Métricas del modelo:**

| Métrica | Descripción |
|---------|-------------|
| `test.roc_auc` | AUC en conjunto de test (split aleatorio 30%) |
| `val.roc_auc` | AUC en validación temporal (codmes=201912) |
| `test.precision` / `test.recall` | Precisión y recall en test |
| `test.log_loss` | Log-loss del modelo |

**Métricas de monitoreo PSI:**

| Métrica | Descripción |
|---------|-------------|
| `monitor.psi_score_deciles` | PSI de los deciles del score (train vs val). OK < 0.10 |
| `monitor.n_raw_alert` | N° variables crudas con PSI > 0.25 (ALERT) |
| `monitor.n_raw_warn` | N° variables crudas con PSI 0.10-0.25 (WARN) |
| `monitor.n_proc_alert` | N° variables procesadas con PSI > 0.25 |
| `monitor.val_auc` | AUC en validación (para referencia rápida) |
| `monitor.val_recall` | Recall en validación con umbral 0.5 |

**Artefactos registrados:**
- `model/` — modelo XGBoost serializado (listo para inferencia)
- `feature_importance.csv` — importancia de variables
- `psi_raw_variables.csv` — PSI variable a variable (crudas)
- `psi_processed_variables.csv` — PSI variable a variable (procesadas)
- `psi_score_deciles.csv` — PSI por decil del score
- `recall_by_decile.csv` — Recall acumulado por decil

### Model Registry

En MLflow, menú **Models** → `cu_venta_xgb`:
- La versión más reciente está en stage **Staging**
- Desde aquí se puede promover a **Production** manualmente

---

## 11. Ejecuciones subsecuentes

Para ejecutar el pipeline nuevamente (con datos nuevos o para reentrenar):

### 1. (Opcional) Actualizar el CSV en MinIO

Si los datos cambiaron, sube el nuevo archivo:

```powershell
docker run --rm `
  --network ml-pipeline_ml-network `
  -v "C:\ruta\al\nuevo\Data_CU_venta.csv:/tmp/Data_CU_venta.csv" `
  --entrypoint /bin/sh `
  minio/mc:latest -c `
  "mc alias set local http://minio:9000 minioadmin minioadmin && mc cp /tmp/Data_CU_venta.csv local/cu-venta-raw/raw/Data_CU_venta.csv"
```

MinIO asigna automáticamente un nuevo `VersionId` al objeto (versionado habilitado), que quedará registrado en MLflow para trazabilidad.

### 2. Disparar el pipeline

```powershell
cd C:\Users\<tu_usuario>\Desktop\Versionamiento\ml-pipeline
docker compose exec airflow-scheduler bash -c "airflow dags trigger cu_venta_ml_pipeline"
```

Cada ejecución crea un nuevo run en MLflow con su propio `run_id`, métricas y artefactos, sin sobrescribir los anteriores.

---

## 12. Solución de problemas comunes

### Error: `Docker Desktop is unable to start`

**Causa:** Docker Desktop no está iniciado.  
**Solución:** Abre Docker Desktop desde el menú de inicio. Espera a que el ícono de la ballena quede estático en la barra de tareas.

### Error: `database "mlflow" does not exist`

**Causa:** La base de datos de MLflow no fue creada manualmente.  
**Solución:**
```powershell
cd C:\Users\<tu_usuario>\Desktop\Versionamiento\ml-pipeline
docker compose exec postgres psql -U airflow -c "CREATE DATABASE mlflow;"
docker compose restart mlflow
```

### Error: `Listening at: http://127.0.0.1:5000` (MLflow no accesible desde Airflow)

**Causa:** Versiones antiguas del compose usaban YAML multi-línea que generaba flags incorrectos.  
**Solución:** El `docker-compose.yml` actual ya usa `-c "... --host 0.0.0.0 ..."` en una sola línea (`>-`). Si ocurre, verifica que el comando del servicio `mlflow` use `>-` (no `>`).

### Error: `InvalidAccessKeyId` en la tarea `ingest`

**Causa:** El cliente boto3 de `ingestion.py` no usaba el endpoint de MinIO.  
**Solución:** Ya corregido en `src/ingestion.py`. La función `_get_s3_client()` lee `MLFLOW_S3_ENDPOINT_URL` del entorno. Si persiste, verifica que el `.env` tenga:
```
MLFLOW_S3_ENDPOINT_URL=http://minio:9000
```

### Tarea `ingest` con run_id en `up_for_retry` durante mucho tiempo

**Causa:** El scheduler de Airflow puede tardar hasta 5 minutos en procesar un run tras el primer intento fallido.  
**Solución:** Esperar. El reintento es automático (`retries: 1`).

### Error `minio/mc:RELEASE.2024-05-03T06-34-27Z: not found`

**Causa:** Tags de versión específicos de MinIO pueden desaparecer del registro.  
**Solución:** El `docker-compose.yml` actual ya usa `minio/mc:latest` y `minio/minio:latest`.

### Ver logs de cualquier servicio

```powershell
cd C:\Users\<tu_usuario>\Desktop\Versionamiento\ml-pipeline

docker compose logs airflow-scheduler --tail=50
docker compose logs mlflow --tail=50
docker compose logs airflow-web --tail=50
docker compose logs postgres --tail=20
```

### Ver log de una tarea específica de Airflow

```powershell
# Listar runs para obtener el execution_date
docker compose exec airflow-scheduler bash -c "airflow dags list-runs -d cu_venta_ml_pipeline --no-backfill 2>/dev/null | head -5"

# Leer el log de una tarea (reemplaza la fecha y tarea)
docker compose exec airflow-scheduler bash -c "cat /opt/airflow/logs/dag_id=cu_venta_ml_pipeline/run_id=manual__2026-04-07T16\:11\:59+00\:00/task_id=train/attempt=1.log | tail -60"
```

---

## 13. Apagar los servicios

### Apagar preservando datos (recomendado)

```powershell
cd C:\Users\<tu_usuario>\Desktop\Versionamiento\ml-pipeline
docker compose down
```

Los datos de PostgreSQL, MinIO y los logs de Airflow se preservan en volúmenes Docker.  
Al volver a ejecutar `docker compose up -d`, todo retoma donde quedó.

### Apagar y eliminar todos los datos (reset total)

```powershell
docker compose down -v
```

Esto elimina los volúmenes: perderás los experimentos de MLflow, los buckets de MinIO y la metadata de Airflow.  
Deberás repetir los pasos 4 (crear `.env`), 5 (crear DB mlflow), 6 (subir CSV), 7 (configurar variables).

---

## Referencia rápida — Comandos del día a día

```powershell
# Ir al directorio del proyecto
cd C:\Users\<tu_usuario>\Desktop\Versionamiento\ml-pipeline

# Levantar todos los servicios
docker compose up -d

# Verificar estado de servicios
docker compose ps

# Verificar que MLflow responde
docker compose exec airflow-scheduler bash -c "curl -sf http://mlflow:5000/health && echo OK"

# Disparar el pipeline
docker compose exec airflow-scheduler bash -c "airflow dags trigger cu_venta_ml_pipeline"

# Ver estado de las tareas del último run
docker compose exec airflow-scheduler bash -c "airflow dags list-runs -d cu_venta_ml_pipeline --no-backfill 2>/dev/null | head -3"

# Ver logs en tiempo real del scheduler
docker compose logs -f airflow-scheduler

# Apagar preservando datos
docker compose down
```

---

## URLs de las interfaces

| Servicio | URL | Usuario | Contraseña |
|---------|-----|---------|-----------|
| Airflow UI | http://localhost:8080 | admin | admin |
| MLflow UI | http://localhost:5000 | — | — |
| MinIO UI | http://localhost:9001 | minioadmin | minioadmin |
