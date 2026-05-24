import platform
import sys

import gdown
import joblib
import matplotlib
import numpy as np
import pandas as pd
import psutil
import pyarrow
import seaborn as sns
import sklearn
from dotenv import load_dotenv


def format_gb(bytes_value):
    return bytes_value / (1024 ** 3)


def main():
    load_dotenv()

    memory = psutil.virtual_memory()

    print("Entorno Python operativo.")
    print(f"Python: {sys.version.split()[0]}")
    print(f"pandas: {pd.__version__}")
    print(f"numpy: {np.__version__}")
    print(f"scikit-learn: {sklearn.__version__}")
    print(f"pyarrow: {pyarrow.__version__}")
    print(f"matplotlib: {matplotlib.__version__}")
    print(f"seaborn: {sns.__version__}")
    print(f"joblib: {joblib.__version__}")
    print(f"gdown: {gdown.__version__}")
    print(f"RAM total aproximada: {format_gb(memory.total):.2f} GB")
    print(f"CPU/plataforma: {platform.processor() or platform.machine()}")
    print(f"Sistema: {platform.system()} {platform.release()}")
    print("Comprobacion finalizada correctamente.")


if __name__ == "__main__":
    main()
