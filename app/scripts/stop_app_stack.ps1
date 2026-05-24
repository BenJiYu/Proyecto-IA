$ErrorActionPreference = "Stop"

$stoppedPids = New-Object System.Collections.Generic.List[int]

function Stop-ManagedProcess {
    param(
        [int]$ProcessId,
        [string]$Reason
    )

    if ($ProcessId -le 0) {
        return
    }
    if ($stoppedPids.Contains($ProcessId)) {
        return
    }

    try {
        $process = Get-Process -Id $ProcessId -ErrorAction Stop
        Stop-Process -Id $ProcessId -Force -ErrorAction Stop
        $stoppedPids.Add($ProcessId) | Out-Null
        Write-Host ("Cerrado PID {0} ({1}) por {2}." -f $ProcessId, $process.ProcessName, $Reason)
    }
    catch {
        Write-Host ("No se pudo cerrar PID {0} por {1}: {2}" -f $ProcessId, $Reason, $_.Exception.Message)
    }
}

function Stop-ByPort {
    param(
        [int]$Port,
        [string]$Label
    )

    $pids = Get-NetTCPConnection -LocalPort $Port -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess -Unique

    if (-not $pids) {
        Write-Host ("Sin proceso escuchando en puerto {0} ({1})." -f $Port, $Label)
        return
    }

    foreach ($targetPid in $pids) {
        Stop-ManagedProcess -ProcessId $targetPid -Reason ("puerto {0} ({1})" -f $Port, $Label)
    }
}

function Stop-ByCommandPattern {
    param(
        [string]$Pattern,
        [string]$Label
    )

    $pids = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -like ("*" + $Pattern + "*") } |
        Select-Object -ExpandProperty ProcessId -Unique

    if (-not $pids) {
        Write-Host ("Sin proceso por patron {0} ({1})." -f $Pattern, $Label)
        return
    }

    foreach ($targetPid in $pids) {
        Stop-ManagedProcess -ProcessId $targetPid -Reason ("patron {0} ({1})" -f $Pattern, $Label)
    }
}

Stop-ByPort -Port 8001 -Label "server"
Stop-ByPort -Port 8501 -Label "streamlit"
Stop-ByCommandPattern -Pattern "emitter.main" -Label "emitter"
Stop-ByCommandPattern -Pattern "server.main:app" -Label "server"
Stop-ByCommandPattern -Pattern "consumer_app/app.py" -Label "streamlit"

Start-Sleep -Seconds 1

$remainingIssues = New-Object System.Collections.Generic.List[string]
foreach ($port in @(8001, 8501)) {
    $remaining = Get-NetTCPConnection -LocalPort $port -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess -Unique
    if ($remaining) {
        $remainingIssues.Add(("puerto {0} sigue ocupado por PID(s): {1}" -f $port, ($remaining -join ", "))) | Out-Null
    }
}

$remainingEmitter = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -like "*emitter.main*" } |
    Select-Object -ExpandProperty ProcessId -Unique
if ($remainingEmitter) {
    $remainingIssues.Add(("emitter sigue activo en PID(s): {0}" -f ($remainingEmitter -join ", "))) | Out-Null
}

if ($stoppedPids.Count -eq 0 -and $remainingIssues.Count -eq 0) {
    Write-Host "No se encontraron procesos del stack APP en ejecucion."
    exit 0
}

if ($remainingIssues.Count -gt 0) {
    Write-Host "Quedaron procesos pendientes:"
    foreach ($issue in $remainingIssues) {
        Write-Host ("- " + $issue)
    }
    exit 1
}

Write-Host ("Parada completada. PID cerrados: {0}" -f ($stoppedPids -join ", "))
exit 0
