# RW_test

Benchmark externo orientado a justificar, de forma visual y comprensible, el uso de CSV y Parquet en el proyecto.

Este benchmark no modifica el Data Lake operativo. Trabaja a partir del dataset Gold Clean ya generado y crea copias auxiliares y resultados en el arbol `benchmarks/RW_test`.

Orden previsto de ejecucion:

1. `00_collect_system_info.py`
2. `01_prepare_benchmark_datasets.py`
3. `02_run_rw_benchmark.py`

Nota metodologica:

Los tiempos de lectura y escritura obtenidos en el benchmark dependen del entorno de ejecucion. Por este motivo, se registra informacion basica del sistema, hardware disponible, entorno Python y librerias utilizadas. Esta informacion permite contextualizar los resultados y evita interpretar las mediciones como valores universales independientes del equipo.

El benchmark debe entenderse como una comparacion practica dentro del entorno concreto del proyecto, no como una evaluacion absoluta de rendimiento entre formatos.
