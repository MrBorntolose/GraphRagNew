@echo off
chcp 65001 >nul
set HF_ENDPOINT=https://hf-mirror.com
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1

echo =======================================================
echo   opt-v5 Full Pipeline Run (Anti-No-Bias + Smart Voting)
echo =======================================================

set PYTHON_CMD=D:\python_env\Anaconda3\python.exe
set ROOT=C:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main

echo.
echo [1/5] Graph Build (KNN threshold 0.65, k=5, mentions fix)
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
echo [2/5] Precompute Embeddings
%PYTHON_CMD% %ROOT%\experiments\precompute_embs.py

if %ERRORLEVEL% NEQ 0 (
    echo ERROR in precompute_embs.py
    exit /b 1
)

echo.
echo [3/5] Train GNN (3-layer GAT + attention pooling + focal loss + warmup)
%PYTHON_CMD% %ROOT%\experiments\train_path_gat.py ^
    --graphs_jsonl %ROOT%\artifacts\graphs_train.jsonl ^
    --precomputed_embs %ROOT%\artifacts\precomputed_embs.pt ^
    --batch_size 64 --epochs 50 --lr 2e-4 --hidden_dim 256 --heads 4 --dropout 0.15 --patience 10 --subsample 0.5 --pos_weight 2.0

if %ERRORLEVEL% NEQ 0 (
    echo ERROR in train_path_gat.py
    exit /b 1
)

echo.
echo [4/5] Inference + Evaluation (smart voting + anti-no-bias + context fallback)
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
