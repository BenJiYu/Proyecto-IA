# Entorno de modelado

Este directorio contiene una estructura minima para ejecutar notebooks de Machine Learning en Python con datos tabulares, pandas, scikit-learn y archivos Parquet.

## Requisitos previos

- Python 3.10 o superior.
- Windows PowerShell.
- Acceso a una terminal en este directorio.

## Crear entorno virtual en Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

## Instalar dependencias

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Registrar kernel Jupyter opcional

```powershell
python -m ipykernel install --user --name modeling-env --display-name "Python (modeling-env)"
```

## Comprobacion basica

```powershell
python .\checks\check_environment.py
```

Si las dependencias estan instaladas correctamente, el script mostrara las versiones principales y un mensaje final de comprobacion correcta.

## Uso de Google Colab

En Google Colab no es necesario crear un entorno virtual. Si falta alguna dependencia puntual, puede instalarse desde una celda del notebook.

## Variables de entorno y archivos ignorados

El archivo `.env.example` muestra variables opcionales de configuracion. Si se necesita usar variables locales, copiarlo como `.env` y ajustar los valores.

El archivo `.gitignore` evita incluir entornos virtuales, checkpoints de Jupyter, archivos `.env`, datos, salidas pesadas y modelos serializados.
