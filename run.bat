@echo off
chcp 65001 >nul
echo =======================================================
echo   🚀 GFM-RAG 顶会级全链路运行脚本 (最终冲刺 50+ 版)
echo =======================================================

:: 1. 环境变量配置
set HF_ENDPOINT=https://hf-mirror.com
:: 🌟 强制离线运行，不再尝试连网检查模型，彻底解决 Closed Client Bug
set HF_HUB_OFFLINE=1

:: 2. 强制使用你指定的 Python 路径
set PYTHON_CMD=D:\python_env\Anaconda3\python.exe

if not exist artifacts mkdir artifacts

echo.
echo =======================================================
echo [1/4] 构建强化版负采样图谱 (graph_build.py)
echo =======================================================
:: 🌟 手术 3：加重负采样惩罚，配比调至 1:5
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

echo.
echo =======================================================
echo [2/4] 更新特征字典 (precompute_embs.py)
echo =======================================================
%PYTHON_CMD% experiments\precompute_embs.py

echo.
echo =======================================================
echo [3/4] 训练强化后的 GNN 裁判 (train_path_gat.py)
echo =======================================================
%PYTHON_CMD% experiments\train_path_gat.py ^
    --graphs_jsonl artifacts\graphs_train.jsonl ^
    --precomputed_embs artifacts\precomputed_embs.pt ^
    --batch_size 64 ^
    --epochs 30 ^
    --lr 3e-4 ^
    --patience 8

echo.
echo =======================================================
echo [4/4] 执行分歧仲裁推理与高召回 SP 评测 (run_inference.py)
echo =======================================================
%PYTHON_CMD% experiments\run_inference.py

echo.
echo =======================================================
echo   🎉 全链路运行完毕。祝您的 F1 成功突破 50 大关！
echo =======================================================
pause
