# Proyecto IA - Gas Turbine IA and Big Data

Repositorio de entrega del proyecto de IA aplicado a datos de turbina de gas. El repositorio contiene codigo, configuracion, notebooks e informes finales en DOCX. No incluye datasets reales, modelos entrenados ni salidas generadas pesadas; esos artefactos se regeneran al ejecutar los pipelines o se incorporan localmente fuera de Git.

Repositorio remoto previsto:

```text
https://github.com/BenJiYu/Proyecto-IA
```

## Estructura

```text
app/       Aplicacion local: emitter, backend FastAPI y dashboard Streamlit.
datalake/  Pipeline de ingesta, limpieza, validacion, Gold, EDA y datasets finales.
models/    Notebooks, scripts e informes finales de modelado predictivo/analitico.
```

## Que Incluye

- Codigo Python de los tres bloques del proyecto.
- Configuraciones JSON/YAML necesarias para ejecutar los procesos.
- Notebooks principales de modelado.
- `requirements.txt` por bloque.
- Metadatos ligeros necesarios para la app, como diccionario y orden de tags.
- Informes DOCX finales o mejorados de la entrega.
- `.gitkeep` para conservar carpetas necesarias vacias.

## Que No Incluye

Por limpieza, reproducibilidad y limites de GitHub, quedan excluidos:

- entornos virtuales `.venv`;
- caches de Python, Jupyter y pytest;
- TXT auxiliares generados;
- logs de ejecucion;
- datasets Excel, CSV pesado y Parquet;
- metricas, exports y figuras generadas;
- modelos entrenados `.joblib`, `.pkl` o `.pickle`;
- productos runtime de la app;
- directorios de trabajo duplicados o auxiliares como `models/apartado 7/` y `models/COLAB models/`.

Los informes DOCX se conservan como evidencia de la entrega. Si se ejecutan los notebooks o scripts, cada clon puede generar sus propios TXT, figuras, metricas, datasets, modelos e informes.

## Requisitos

- Windows con PowerShell.
- Python 3.10 o superior.
- Git.
- Espacio local suficiente para datos y artefactos generados. El repositorio Git es ligero, pero los datasets y modelos pueden ocupar varios GB cuando se regeneran.

Cada bloque tiene su propio entorno recomendado para evitar mezclar dependencias.

## Instalacion Rapida

Clonar el repositorio:

```powershell
git clone https://github.com/BenJiYu/Proyecto-IA.git
cd Proyecto-IA
```

Instalar la aplicacion:

```powershell
cd app
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Instalar el Data Lake:

```powershell
cd ..\datalake
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Instalar modelado:

```powershell
cd ..\models
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducibilidad

El repositorio esta preparado para reproducir el trabajo a partir de datos fuente y artefactos locales, pero no sube esos artefactos a Git.

Flujo recomendado:

1. Colocar los Excel mensuales fuente en:

```text
datalake/TurbinaGas_DataLake/00_landing/incoming/
```

Los nombres esperados siguen el patron:

```text
TG_SENSORES_YYYY_MM.xlsx
```

2. Ejecutar el pipeline de Data Lake desde `datalake/`:

```powershell
python scripts/01_landing_check.py
python scripts/02_raw_to_bronze.py
python scripts/03_clean_bronze_to_silver.py
python scripts/04_build_gold_clean.py
python scripts/transform/01_build_processed_dataset.py
python scripts/transform/02_generate_final_model_datasets.py
python scripts/transform/03_create_operational_labeled_dataset.py
python scripts/99_phase1_closeout.py
```

3. Ejecutar EDA e informes si se quieren regenerar:

```powershell
python analysis/eda/scripts/01_run_complete_eda.py
python analysis/eda/scripts/02_generate_eda_report.py
python analysis/eda/scripts/03_generate_eda_docx.py

python analysis/eda_processed/scripts/01_run_processed_comparative_eda.py
python analysis/eda_processed/scripts/02_generate_processed_eda_report.py
python analysis/eda_processed/scripts/03_generate_processed_eda_docx.py
```

4. Ejecutar los notebooks de `models/` para regenerar metricas, figuras, modelos e informes de Fase 2.

Los notebooks descargan o esperan datasets de entrada segun su configuracion interna. Las salidas generadas quedan ignoradas por Git.

## App Local

La app esta dividida en tres procesos independientes:

- `emitter`: lee lineas crudas y las envia por HTTP.
- `server`: recibe datos, valida, persiste productos locales y ejecuta inferencia si encuentra artefactos de modelos.
- `consumer_app`: dashboard Streamlit que consume solo la API del server.

Desde `app/`:

```powershell
scripts\run_server.bat
scripts\run_emitter.bat
scripts\run_consumer_app.bat
```

URLs locales por defecto:

```text
Server API: http://127.0.0.1:8001
Dashboard:  http://127.0.0.1:8501
```

Para inferencia real, colocar los modelos entrenados en las rutas configuradas bajo `app/server/models/`. Si faltan artefactos, el backend arranca con estados controlados de `artifact_not_found` y la app puede seguir mostrando la parte disponible.

## Informes Versionados

Se mantienen informes DOCX finales o mejorados. Se han excluido informes base duplicados, informes auxiliares de Colab y el directorio `models/apartado 7/` para que la entrega sea mas clara.

Informes principales:

- `datalake/analysis/eda/reports/eda_report.docx`
- `datalake/analysis/eda_processed/reports/eda_processed_report.docx`
- `datalake/analysis/final_models/reports/final_models_report.docx`
- `models/INFORME FINAL FASE 2 MEJORADO.docx`
- `models/LOCAL_vs_COLAB_mejorado.docx`
- `models/*/reports/informe_resultados_*_mejorado.docx`

## Comprobaciones Antes De Subir

Desde la raiz del repositorio:

```powershell
git status --ignored
git add --dry-run .
```

El primer commit recomendado:

```powershell
git add .
git commit -m "Initial project import"
git push -u origin main
```

## Notas

- No subir datos reales ni modelos entrenados directamente a Git.
- Para compartir artefactos pesados, usar un canal externo como Git LFS, Google Drive, Zenodo o Hugging Face.
- El repositorio esta pensado para entrega academica y reproduccion local, no como paquete Python instalable.
