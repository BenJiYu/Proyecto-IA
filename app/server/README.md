# Server

`server` es el backend local de la aplicacion.

Responsabilidades:

- recibir lineas crudas por API HTTP desde `emitter`;
- validar el numero de campos y reconstruir los 72 tags segun `tag_schema.json`;
- mapear tags a variables mediante `data/metadata/tag_dictionary.csv`;
- ejecutar los modelos disponibles con fallback controlado si faltan dependencias o artefactos;
- guardar RAW estructurado con `predicted_operational_state` como columna final;
- registrar por fila las salidas de modelos en `logs/server_inference_log.csv`;
- publicar productos JSON para la futura app Streamlit.

No importa codigo de `emitter` ni de `consumer_app`. Tampoco depende de lecturas directas realizadas desde otros subproyectos.

## Endpoints principales

- `GET /health`: comprobacion simple para el emitter.
- `GET /status`: estado del backend, buffer, productos y modelos.
- `POST /ingest`: recibe `{"raw_line": "..."}`.
- `GET /api/latest`: ultimo estado operacional.
- `GET /api/live-values`: valores visibles del ultimo registro.
- `GET /api/variables`: metadata de variables para selectores visuales.
- `GET /api/power`: resultado de regresion de potencia.
- `GET /api/anomalies`: resultado de anomaly detection.
- `GET /api/inference-history?limit=60`: historico reciente de estado, potencia y anomalia por registro.
- `GET /api/raw-summary`: resumen del RAW persistido.
- `GET /api/history?tag=gen_act_pwr&limit=60&source=auto`: historico desde buffer o RAW.
- `GET /api/digital-twin?regime=low`: referencia estatica de digital twin agrupada por zonas.
- `POST /admin/reset-buffer`: limpia el buffer en memoria para desarrollo local.
- `POST /admin/clear-products`: limpia productos JSON generados para desarrollo local.

## Ejecucion

Desde la raiz del proyecto:

```bat
scripts\run_server.bat
```

El servidor local queda configurado en `http://127.0.0.1:8001`.

Antes de arrancar el servidor real, instala las dependencias del proyecto:

```bat
pip install -r requirements.txt
```

## Digital Twin Reference

El dataset fuente estatico de digital twin vive en `models/digital_twin/TG_dataset_digital_twin_v1.parquet`.

La referencia derivada se genera offline con:

```bat
.venv\Scripts\python.exe -m server.scripts.build_digital_twin_reference
```

Archivos generados:

- `models/digital_twin/digital_twin_reference.parquet`
- `models/digital_twin/digital_twin_reference_summary.json`

La referencia no usa anomalias ni inferencia. Solo resume el comportamiento esperado por regimen estable:

- `stop`
- `low`
- `medium`
- `high`

Se excluyen estados no estables como `startup_shutdown_or_transient`.
