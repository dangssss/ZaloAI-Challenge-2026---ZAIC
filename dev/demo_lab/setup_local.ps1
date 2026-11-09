$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $repoRoot

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw 'uv is required. Install uv, then rerun demo_lab/setup_local.ps1.'
}

uv python install 3.12
$venvPython = Join-Path $repoRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $venvPython)) {
    uv venv --python 3.12 .venv
}
uv pip install --python $venvPython --index-url https://download.pytorch.org/whl/cu130 'torch==2.14.1+cu130'
uv pip install --python $venvPython -r (Join-Path $PSScriptRoot 'requirements-local.txt')
& $venvPython -m ipykernel install --user --name datamate-local --display-name 'DataMate Local GPU'

@'
import torch
print(f"Python environment ready; torch={torch.__version__}; CUDA build={torch.version.cuda}")
print(f"CUDA available={torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit('PyTorch cannot see a CUDA GPU. Check the NVIDIA driver before running the lab.')
print(f"GPU={torch.cuda.get_device_name(0)}; VRAM={torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GiB")
'@ | & $venvPython -
