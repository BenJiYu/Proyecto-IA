# Emitter

`emitter` simulara una fuente local de emision de datos.

Lee lineas crudas desde el TXT configurado en `config/emitter_config.json`, comprueba la disponibilidad del SERVER mediante HTTP y envia cada linea mediante `POST /ingest`.

El emitter no valida, transforma, etiqueta ni interpreta los datos. La comunicacion con el backend se realiza exclusivamente mediante API HTTP.

No debe importar codigo de `server` ni de `consumer_app`.

Ejecucion desde la raiz del proyecto:

```bat
scripts\run_emitter.bat
```

Opciones utiles para pruebas:

```bat
.venv\Scripts\python.exe -m emitter.main --max-lines 200 --delay-seconds 0
.venv\Scripts\python.exe -m emitter.main --max-lines 500 --delay-seconds 0.05
.venv\Scripts\python.exe -m emitter.main --loop --delay-seconds 1
```

Parada del stack local:

```bat
scripts\stop_app_stack.bat
```
