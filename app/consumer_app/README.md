# Consumer App

`consumer_app` es la aplicacion visual de consumo desarrollada con Streamlit.

Consulta informacion del `server` exclusivamente mediante API HTTP y la muestra en un dashboard industrial de pantalla unica.

No debe leer archivos directamente desde `server` ni importar codigo de `emitter` o `server`.

Vista actual:

- cabecera superior con `TURBINA DE GAS`, estado de conexion, URL del server y `Last valid data (UTC)`;
- diagrama de turbina como elemento central;
- lecturas distribuidas por zonas conceptuales de la turbina;
- bloque `Power Performance` con potencia real y esperada, mas historico superpuesto;
- historico multivariable con hasta 5 series;
- estado operacional actual;
- contador de filas RAW persistidas;
- bloque `Digital Twin Reference` servido por API, agrupado por zonas funcionales.

La zona viva se refresca cada 5 segundos usando polling HTTP desde Streamlit.
Si el server no esta disponible, la app muestra un aviso claro sin leer archivos internos del backend.

El bloque de digital twin no calcula anomalias ni inferencia. Solo muestra la referencia estatica esperada para el regimen seleccionado (`stop`, `low`, `medium`, `high`) usando la API del server.
