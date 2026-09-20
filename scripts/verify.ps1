[CmdletBinding()]
param (
    [switch]$IncludeExternalValidation
)

$ErrorActionPreference = "Stop"

# Resolver la raíz del proyecto a partir de la ubicación de este script
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location -LiteralPath $ProjectRoot

# Asegurar PYTHONPATH en la raíz del proyecto para resolución de paquetes
$env:PYTHONPATH = $ProjectRoot

# Resolver ruta absoluta del intérprete de Python en .venv
$PythonExePath = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $PythonExePath)) {
    Write-Error "ERROR: No se encontró el intérprete de Python del entorno virtual en: '$PythonExePath'. Asegúrate de que .venv esté inicializado."
    exit 1
}

$PythonExe = (Resolve-Path -LiteralPath $PythonExePath).Path

# Imprimir información del intérprete utilizado
Write-Host "Intérprete Python (.venv): $PythonExe"
& $PythonExe --version
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

# Obtener dinámicamente la versión menor real del intérprete virtual
$PythonVersion = (& $PythonExe -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')").Trim()

# 1. Verificación estática de linter con Ruff
Write-Host "--> Ejecutando Ruff check..."
& $PythonExe -m ruff check .
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

# 2. Verificación estática de tipos con Mypy
Write-Host "--> Ejecutando Mypy typecheck (versión target: $PythonVersion)..."
& $PythonExe -m mypy . --ignore-missing-imports --python-version $PythonVersion
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

# 3. Ejecución de suite de pruebas con Pytest
if ($IncludeExternalValidation) {
    Write-Host "--> Ejecutando Pytest (suite completa, incluyendo external_validation)..."
    & $PythonExe -m pytest --basetemp .pytest-audit-tmp
} else {
    Write-Host "--> Ejecutando Pytest (excluyendo external_validation por defecto)..."
    & $PythonExe -m pytest --basetemp .pytest-audit-tmp -k "not external_validation"
}

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

exit 0
