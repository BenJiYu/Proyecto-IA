from __future__ import annotations

import getpass
import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd

from rw_benchmark_common import build_logger, ensure_directories, load_config, resolve_paths

try:
    import psutil  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    psutil = None


NO_DISPONIBLE = "no_disponible"


def get_package_version(package_name: str) -> str:
    try:
        return metadata.version(package_name)
    except metadata.PackageNotFoundError:
        return NO_DISPONIBLE


def safe_round_gb(value_bytes: int | float | None) -> str:
    if value_bytes is None:
        return NO_DISPONIBLE
    return f"{(float(value_bytes) / (1024 ** 3)):.2f}"


def collect_disk_summary(benchmark_root: Path) -> dict[str, str]:
    disk_info: dict[str, str] = {
        "unidad_o_disco_benchmark": benchmark_root.drive or NO_DISPONIBLE,
        "espacio_total_disco_gb": NO_DISPONIBLE,
        "espacio_libre_disco_gb": NO_DISPONIBLE,
        "tipo_almacenamiento": NO_DISPONIBLE,
        "sistema_archivos": NO_DISPONIBLE,
    }

    try:
        usage = os.statvfs(benchmark_root) if os.name != "nt" else None
        if usage is not None:
            disk_info["espacio_total_disco_gb"] = safe_round_gb(usage.f_frsize * usage.f_blocks)
            disk_info["espacio_libre_disco_gb"] = safe_round_gb(usage.f_frsize * usage.f_bavail)
    except OSError:
        pass

    if psutil is not None:
        try:
            usage = psutil.disk_usage(str(benchmark_root))
            disk_info["espacio_total_disco_gb"] = safe_round_gb(usage.total)
            disk_info["espacio_libre_disco_gb"] = safe_round_gb(usage.free)
        except Exception:  # noqa: BLE001
            pass

        try:
            drive_letter = benchmark_root.drive.upper()
            for partition in psutil.disk_partitions(all=False):
                if partition.device.upper().startswith(drive_letter):
                    disk_info["sistema_archivos"] = partition.fstype or NO_DISPONIBLE
                    break
        except Exception:  # noqa: BLE001
            pass

    if os.name == "nt" and benchmark_root.drive:
        storage_type = detect_windows_storage_type(benchmark_root.drive)
        if storage_type:
            disk_info["tipo_almacenamiento"] = storage_type

    return disk_info


def detect_windows_storage_type(drive_letter: str) -> str:
    powershell_script = f"""
$drive = '{drive_letter}'
try {{
    $logical = Get-CimInstance Win32_LogicalDisk -Filter "DeviceID='$drive'"
    if ($null -eq $logical) {{
        [pscustomobject]@{{ tipo='no_disponible' }} | ConvertTo-Json -Compress
        exit
    }}
    $partition = Get-CimAssociatedInstance -InputObject $logical -ResultClassName Win32_DiskPartition | Select-Object -First 1
    $disk = if ($partition) {{ Get-CimAssociatedInstance -InputObject $partition -ResultClassName Win32_DiskDrive | Select-Object -First 1 }} else {{ $null }}
    $media = if ($disk -and $disk.MediaType) {{ $disk.MediaType }} else {{ $null }}
    $iface = if ($disk -and $disk.InterfaceType) {{ $disk.InterfaceType }} else {{ $null }}
    $model = if ($disk -and $disk.Model) {{ $disk.Model }} else {{ $null }}
    $parts = @()
    if ($media) {{ $parts += $media }}
    if ($iface) {{ $parts += $iface }}
    if ($model) {{ $parts += $model }}
    $tipo = if ($parts.Count -gt 0) {{ ($parts -join ' | ') }} else {{ 'no_disponible' }}
    [pscustomobject]@{{ tipo=$tipo }} | ConvertTo-Json -Compress
}} catch {{
    [pscustomobject]@{{ tipo='no_disponible' }} | ConvertTo-Json -Compress
}}
"""

    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", powershell_script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            check=False,
        )
        if not result.stdout.strip():
            return NO_DISPONIBLE
        data = json.loads(result.stdout.strip())
        return str(data.get("tipo") or NO_DISPONIBLE)
    except Exception:  # noqa: BLE001
        return NO_DISPONIBLE


def collect_cpu_ram_info() -> dict[str, str]:
    info = {
        "nucleos_fisicos": NO_DISPONIBLE,
        "nucleos_logicos": NO_DISPONIBLE,
        "memoria_ram_total_gb": NO_DISPONIBLE,
        "memoria_ram_disponible_gb": NO_DISPONIBLE,
        "cpu_freq_actual_mhz": NO_DISPONIBLE,
        "cpu_freq_max_mhz": NO_DISPONIBLE,
        "uso_cpu_porcentaje_en_inicio": NO_DISPONIBLE,
        "uso_ram_porcentaje_en_inicio": NO_DISPONIBLE,
    }

    if psutil is None:
        return info

    try:
        info["nucleos_fisicos"] = str(psutil.cpu_count(logical=False) or NO_DISPONIBLE)
        info["nucleos_logicos"] = str(psutil.cpu_count(logical=True) or NO_DISPONIBLE)
        memory = psutil.virtual_memory()
        info["memoria_ram_total_gb"] = safe_round_gb(memory.total)
        info["memoria_ram_disponible_gb"] = safe_round_gb(memory.available)
        info["uso_ram_porcentaje_en_inicio"] = f"{memory.percent:.2f}"
        info["uso_cpu_porcentaje_en_inicio"] = f"{psutil.cpu_percent(interval=0.2):.2f}"
        frequency = psutil.cpu_freq()
        if frequency is not None:
            info["cpu_freq_actual_mhz"] = f"{frequency.current:.2f}"
            info["cpu_freq_max_mhz"] = f"{frequency.max:.2f}" if frequency.max else NO_DISPONIBLE
    except Exception:  # noqa: BLE001
        return info

    return info


def main() -> None:
    config = load_config()
    paths = resolve_paths(config)
    files = config["files"]
    logging_config = config["logging"]

    results_dir = paths["results"]
    logs_dir = paths["logs"]
    ensure_directories(results_dir, logs_dir)

    log_path = logs_dir / files["system_info_log"]
    logger = build_logger(
        log_path=log_path,
        level_name=str(logging_config.get("level", "INFO")),
        console_output=bool(logging_config.get("console_output", True)),
        file_output=bool(logging_config.get("file_output", True)),
    )

    benchmark_root = paths["benchmark_root"]
    dataset_source = paths["gold_clean_source"]
    ensure_directories(benchmark_root)

    cpu_ram_info = collect_cpu_ram_info()
    disk_info = collect_disk_summary(benchmark_root)

    environment_prefix = os.environ.get("VIRTUAL_ENV") or (
        sys.prefix if sys.prefix != sys.base_prefix else NO_DISPONIBLE
    )

    record: dict[str, Any] = {
        "timestamp_ejecucion": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "benchmark_name": config["project"]["benchmark_name"],
        "sistema_operativo": platform.system() or NO_DISPONIBLE,
        "version_sistema_operativo": f"{platform.release()} | {platform.version()}",
        "arquitectura": platform.machine() or NO_DISPONIBLE,
        "nombre_equipo": socket.gethostname() or NO_DISPONIBLE,
        "procesador": platform.processor() or platform.uname().processor or NO_DISPONIBLE,
        "nucleos_fisicos": cpu_ram_info["nucleos_fisicos"],
        "nucleos_logicos": cpu_ram_info["nucleos_logicos"],
        "memoria_ram_total_gb": cpu_ram_info["memoria_ram_total_gb"],
        "python_version": platform.python_version(),
        "pandas_version": get_package_version("pandas"),
        "pyarrow_version": get_package_version("pyarrow"),
        "yaml_version": get_package_version("PyYAML"),
        "ruta_proyecto": str(Path(__file__).resolve().parents[3]),
        "ruta_benchmark": benchmark_root.as_posix(),
        "ruta_dataset_origen": dataset_source.as_posix(),
        "unidad_o_disco_benchmark": disk_info["unidad_o_disco_benchmark"],
        "espacio_total_disco_gb": disk_info["espacio_total_disco_gb"],
        "espacio_libre_disco_gb": disk_info["espacio_libre_disco_gb"],
        "tipo_almacenamiento": disk_info["tipo_almacenamiento"],
        "sistema_archivos": disk_info["sistema_archivos"],
        "usuario_ejecucion": getpass.getuser() or NO_DISPONIBLE,
        "entorno_virtual": environment_prefix,
        "ruta_interprete_python": Path(sys.executable).as_posix(),
        "cpu_freq_actual_mhz": cpu_ram_info["cpu_freq_actual_mhz"],
        "cpu_freq_max_mhz": cpu_ram_info["cpu_freq_max_mhz"],
        "memoria_ram_disponible_gb": cpu_ram_info["memoria_ram_disponible_gb"],
        "uso_cpu_porcentaje_en_inicio": cpu_ram_info["uso_cpu_porcentaje_en_inicio"],
        "uso_ram_porcentaje_en_inicio": cpu_ram_info["uso_ram_porcentaje_en_inicio"],
        "observaciones": (
            "Ficha de entorno para contextualizar benchmark RW_test. "
            "Resultado orientado a presentacion y comparacion interna del proyecto."
        ),
    }

    output_path = results_dir / files["system_info"]
    pd.DataFrame([record]).to_csv(output_path, index=False, encoding="utf-8")

    logger.info("Informacion de sistema recopilada correctamente.")
    logger.info("CSV generado: %s", output_path.as_posix())

    print("System info collection completed.")
    print()
    print(f"Benchmark: {record['benchmark_name']}")
    print(f"Sistema operativo: {record['sistema_operativo']} | {record['version_sistema_operativo']}")
    print(f"Procesador: {record['procesador']}")
    print(
        "RAM total / disponible (GB): "
        f"{record['memoria_ram_total_gb']} / {record['memoria_ram_disponible_gb']}"
    )
    print(f"Almacenamiento: {record['tipo_almacenamiento']}")
    print(f"Python / pandas / pyarrow: {record['python_version']} / {record['pandas_version']} / {record['pyarrow_version']}")
    print(f"CSV generado: {output_path.as_posix()}")
    print(f"Log generado: {log_path.as_posix()}")


if __name__ == "__main__":
    main()
