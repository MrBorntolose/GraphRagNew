@echo off
chcp 65001 >nul
set HF_HUB_OFFLINE=1
set HF_ENDPOINT=https://hf-mirror.com
set PYTHON_CMD=D:\python_env\Anaconda3\python.exe

echo =======================================================
echo   [1/4] Building augmented graph (graph_build.py)
echo =======================================================
%PYTHON_CMD% experiments\graph_build.py ^
    --qa_json data\dev.json ^
    --para_jsonl para_with_hyperlink.jsonl ^
    --para_sqlite artifacts\para.sqlite3 ^
    --out_jsonl artifacts\graphs_train.jsonl ^
    --max_nodes 128 ^
    --max_depth 4 ^
    --max_paths 128 ^
    --max_branch 15 ^
    --neg_per_pos 5

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] graph_build.py failed with error code %ERRORLEVEL%
    exit /b %ERRORLEVEL%
)

echo.
echo =======================================================
echo   [2/4] Precompute embeddings (precompute_embs.py)
echo =======================================================
%PYTHON_CMD% experiments\precompute_embs.py

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] precompute_embs.py failed with error code %ERRORLEVEL%
    exit /b %ERRORLEVEL%
)

echo.
echo =======================================================
echo   [3/4] Train GNN path scorer (train_path_gat.py)
echo =======================================================
%PYTHON_CMD% experiments\train_path_gat.py ^
    --graphs_jsonl artifacts\graphs_train.jsonl ^
    --precomputed_embs artifacts\precomputed_embs.pt ^
    --batch_size 64 ^
    --epochs 10 ^
    --lr 3e-4

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] train_path_gat.py failed with error code %ERRORLEVEL%
    exit /b %ERRORLEVEL%
)

echo.
echo =======================================================
echo   [4/4] Run inference and evaluation (run_inference.py)
echo =======================================================
%PYTHON_CMD% experiments\run_inference.py

if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] run_inference.py failed with error code %ERRORLEVEL%
    exit /b %ERRORLEVEL%
)

echo.
echo =======================================================
echo   Pipeline completed successfully!
echo =======================================================
