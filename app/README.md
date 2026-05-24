# APP

APP es un proyecto local compuesto por tres subproyectos independientes: `emitter`, `server` y `consumer_app`.

La estructura inicial ya esta preparada. `emitter`, `server` y `consumer_app` tienen una primera implementacion funcional.

## Subproyectos

- `emitter`: simula una fuente local de emision de datos y envia lineas crudas al server por HTTP.
- `server`: backend local. Recibe datos por API HTTP, valida, almacena informacion interna y sirve productos por API HTTP.
- `consumer_app`: aplicacion visual en Streamlit. Consume informacion del `server` exclusivamente mediante API HTTP.

## Regla de comunicacion

La comunicacion entre `emitter`, `server` y `consumer_app` debe realizarse exclusivamente mediante API HTTP.

No debe haber imports cruzados entre subproyectos ni lectura directa de carpetas de otro subproyecto.

Los tres subproyectos solo comparten el entorno Python comun, `requirements.txt`, este README global, `.gitignore` y los scripts de arranque ubicados en `scripts`.

## Instalacion basica

Desde la raiz del proyecto:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Ejecucion futura

La aplicacion se ejecutara como tres procesos separados:

```bat
scripts\run_server.bat
scripts\run_emitter.bat
scripts\run_consumer_app.bat
scripts\stop_app_stack.bat
```

Los scripts usan automaticamente `.venv\Scripts\python.exe` si existe. En este equipo el puerto `8000` esta ocupado por otro programa, por lo que la configuracion local del proyecto usa `http://127.0.0.1:8001`.

La app visual compacta queda disponible en `http://127.0.0.1:8501` cuando se ejecuta `scripts\run_consumer_app.bat`.

Para pruebas cortas del emitter:

```bat
.venv\Scripts\python.exe -m emitter.main --max-lines 200 --delay-seconds 0
```

## Datos, modelos y assets

Los archivos reales de datos, modelos, assets e informacion de referencia se copiaran manualmente despues en sus carpetas correspondientes.
