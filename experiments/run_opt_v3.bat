@echo off
chcp 65001 >nul
set HF_ENDPOINT=https://hf-mirror.com
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1

echo =======================================================
echo   opt-v3 Full Pipeline Run
echo =======================================================

set PYTHON_CMD=D:\python_env\Anaconda3\python.exe
set ROOT=C:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main

echo.
echo [1/4] Graph Build (with mentions fix + KNN threshold 0.72)
%PYTHON_CMD% %ROOT%\experiments\graph_build.py ^
    --qa_json %ROOT%\data\dev.json ^
    --para_jsonl %ROOT%\para_with_hyperlink.jsonl ^
    --para_sqlite %ROOT%\artifacts\para.sqlite3 ^
    --out_jsonl %ROOT%\artifacts\graphs_train.jsonl ^
    --max_nodes 128 --max_depth 4 --max_paths 128 --max_branch 15 --neg_per_pos 5

if %ERRORLEVEL% NEQ 0 (
    echo ERROR in graph_build.py
    exit /b 1
)

echo.
echo [2/4] Precompute Embeddings
%PYTHON_CMD% %ROOT%\experiments\precompute_embs.py

if %ERRORLEVEL% NEQ 0 (
    echo ERROR in precompute_embs.py
    exit /b 1
)

echo.
echo [3/4] Train GNN (30 epochs + early stopping + LR schedule)
%PYTHON_CMD% %ROOT%\experiments\train_path_gat.py ^
    --graphs_jsonl %ROOT%\artifacts\graphs_train.jsonl ^
    --precomputed_embs %ROOT%\artifacts\precomputed_embs.pt ^
    --batch_size 64 --epochs 30 --lr 3e-4 --patience 8

if %ERRORLEVEL% NEQ 0 (
    echo ERROR in train_path_gat.py
    exit /b 1
)

echo.
echo [4/4] Inference + Evaluation
%PYTHON_CMD% %ROOT%\experiments\run_inference.py

if %ERRORLEVEL% NEQ 0 (
    echo ERROR in run_inference.py
    exit /b 1
)

echo.
echo [5/5] Standalone Evaluation
%PYTHON_CMD% %ROOT%\experiments\eval_standalone.py

echo.
echo =======================================================
echo   Pipeline Complete!
echo =======================================================
