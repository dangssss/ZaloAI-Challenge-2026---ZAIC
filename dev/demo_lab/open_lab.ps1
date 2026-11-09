$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$venvPython = Join-Path $repoRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $venvPython)) {
    throw 'Local environment is missing. Run demo_lab/setup_local.ps1 first.'
}
Set-Location $repoRoot
& $venvPython -m jupyter lab (Join-Path $PSScriptRoot 'DataMate_Lab.ipynb')
