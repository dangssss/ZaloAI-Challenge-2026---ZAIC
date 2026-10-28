@echo off
chcp 65001 >nul
echo =======================================================
echo   DATAMATE 2.0: FINE-TUNING QWEN2.5-1.5B (ROUND 2 SFT) 
echo =======================================================
echo Model:   Qwen/Qwen2.5-1.5B-Instruct
echo Dataset: app/training/sft_round2_plan_dataset.jsonl
echo Output:  app/models/qwen_lora
echo =======================================================

set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1

if exist .venv312\Scripts\python.exe (
    set PY_EXE=.venv312\Scripts\python.exe
) else (
    set PY_EXE=python
)

%PY_EXE% app/training/train_local.py ^
    --base-model "Qwen/Qwen2.5-1.5B-Instruct" ^
    --dataset "app/training/sft_round2_plan_dataset.jsonl" ^
    --output-dir "app/models/qwen_lora" ^
    --epochs 2 ^
    --lr 2e-4 ^
    --batch-size 1 ^
    --grad-accum 16 ^
    --max-len 768

echo.
echo =======================================================
echo Training process completed! Checkpoint in app/models/qwen_lora
pause
