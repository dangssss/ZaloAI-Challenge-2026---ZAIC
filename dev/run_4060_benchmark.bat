@echo off
chcp 65001 >nul
echo =======================================================
echo     DATAMATE 2.0 — RTX 4060 Ti 16GB VRAM RUNNER        
echo =======================================================

set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1

if exist .venv312\Scripts\python.exe (
    set PY_EXE=.venv312\Scripts\python.exe
) else (
    set PY_EXE=python
)

echo Checking GPU and Environment...
%PY_EXE% scripts\test_4060_qwen.py

echo.
echo Running Verification Benchmark...
%PY_EXE% -u scripts\analyze_errors.py

echo.
echo =======================================================
echo Benchmark execution complete.
pause
