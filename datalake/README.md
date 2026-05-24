# Data Lake

Este bloque contiene la Fase 1 del proyecto: ingesta, validacion, limpieza, consolidacion, analisis y preparacion de datasets derivados para modelado.

## Alcance

El flujo principal documentado es:

```text
00_landing/incoming
-> 01_raw/excel_original
-> 02_bronze/parquet_monthly
-> 03_silver/cleaned_monthly
-> 04_gold/final_clean/current
-> 04_gold/final_processed/current
-> 04_gold/final_models/*
```

Ademas del flujo operativo, el directorio incluye scripts e informes para:

- validacion de archivos mensuales;
- conversion a Parquet;
- limpieza estructural;
- generacion de Gold Clean;
- transformaciones conservadoras para datasets finales;
- EDA sobre Gold Clean y datasets procesados;
- benchmark local de lectura/escritura;
- contratos de esquema e informes de cierre.

Los informes de entrega versionados se conservan en formato DOCX dentro de los subdirectorios de analisis.

## Estructura relevante

```text
config/      Configuracion YAML del pipeline.
metadata/    Diccionario y metadatos de sensores.
scripts/     Scripts operativos del pipeline principal y transformaciones.
analysis/    EDA, final models, operational labeling e informes derivados.
benchmarks/  Pruebas de rendimiento de formatos y lectura/escritura.
reports/     Manifiestos, contratos de esquema y resumenes de cierre.
tests/       Pruebas del bloque Data Lake.
```

## Instalacion

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Ejecucion orientativa

Los scripts principales se ejecutan desde la raiz de `datalake`:

```powershell
python scripts/01_landing_check.py
python scripts/02_raw_to_bronze.py
python scripts/03_clean_bronze_to_silver.py
python scripts/04_build_gold_clean.py
python scripts/99_phase1_closeout.py
```

Transformaciones para modelado:

```powershell
python scripts/transform/01_build_processed_dataset.py
python scripts/transform/02_generate_final_model_datasets.py
python scripts/transform/03_create_operational_labeled_dataset.py
```

## Datos y artefactos pesados

Los datasets reales, Parquet, Excel, CSV grandes, TXT auxiliares, logs, figuras y resultados generados no deben subirse al repositorio Git. Estan excluidos por `.gitignore` para evitar superar limites de GitHub y para separar codigo/documentacion de datos runtime.
