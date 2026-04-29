"""
自进化运行脚本 - 整合实验运行、结果记录、经验总结、git push
用法:
  python evolution_runner.py              # 完整运行（构建图→训练→推理→评估→总结→push）
  python evolution_runner.py --inference  # 仅推理+评估+总结+push
  python evolution_runner.py --summary    # 仅总结经验
  python evolution_runner.py --push       # 仅git push

核心流程:
  1. 读取经验知识库(experience_knowledge.json)指导本次优化方向
  2. 运行实验pipeline
  3. 记录结果到experiment_log.json
  4. 总结经验并更新experience_knowledge.json
  5. 如果结果改善，git push到北京时间命名的分支
"""

import json
import os
import sys
import subprocess
import time
import re
import shutil
from datetime import datetime, timezone, timedelta

# 北京时间 UTC+8
BJT = timezone(timedelta(hours=8))

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPERIMENTS_DIR = os.path.join(PROJECT_ROOT, "experiments")
PYTHON_CMD = sys.executable

EXPERIMENT_LOG = os.path.join(EXPERIMENTS_DIR, "experiment_log.json")
EXPERIENCE_FILE = os.path.join(EXPERIMENTS_DIR, "experience_knowledge.json")
OPTIMIZATION_PROPOSALS = os.path.join(EXPERIMENTS_DIR, "optimization_proposals.json")
PREDICTIONS_FILE = os.path.join(PROJECT_ROOT, "artifacts", "predictions.json")
EVAL_METRICS_FILE = os.path.join(PROJECT_ROOT, "artifacts", "eval_metrics.json")
PIPELINE_LOG = os.path.join(EXPERIMENTS_DIR, "pipeline_output.log")
STATUS_FILE = os.path.join(EXPERIMENTS_DIR, "console_status.txt")


def get_bjt_time_str(fmt="%Y%m%d_%H%M%S"):
    return datetime.now(BJT).strftime(fmt)


def get_bjt_branch_name():
    return f"opt-{get_bjt_time_str('%Y%m%d-%H%M')}"


def load_json(filepath, default=None):
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default if default is not None else {}


def save_json(filepath, data):
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def log_status(msg):
    """同时写入控制台和状态文件"""
    timestamp = get_bjt_time_str("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {msg}"
    print(line)
    with open(STATUS_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_command(cmd, label="", log_output=True, timeout=1800):
    """运行命令并记录输出到日志文件"""
    log_status(f"运行: {label or ' '.join(cmd)}")
    try:
        env = os.environ.copy()
        env["HF_ENDPOINT"] = "https://hf-mirror.com"
        env["HF_HUB_OFFLINE"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        with open(PIPELINE_LOG, "a", encoding="utf-8") as log_f:
            log_f.write(f"\n{'='*60}\n[{get_bjt_time_str()}] {label}\n{'='*60}\n")

            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                cwd=PROJECT_ROOT
            )

            last_lines = []
            for line in process.stdout:
                log_f.write(line)
                log_f.flush()
                last_lines.append(line.rstrip())
                if len(last_lines) > 5:
                    last_lines.pop(0)

            process.wait(timeout=timeout)

            # 记录最后50字符到状态文件
            tail_text = "".join(last_lines)[-50:]
            log_status(f"{label} 完成 | 尾部: ...{tail_text}")

            return process.returncode, "".join(last_lines)

    except subprocess.TimeoutExpired:
        process.kill()
        log_status(f"{label} 超时!")
        return -1, "TIMEOUT"
    except Exception as e:
        log_status(f"{label} 异常: {e}")
        return -1, str(e)


def read_experience_for_guidance():
    """读取经验知识库，获取本次优化指导"""
    knowledge = load_json(EXPERIENCE_FILE, {"experiences": [], "patterns": {}, "next_experiments": []})

    guidance = {
        "successful_patterns": knowledge.get("patterns", {}).get("successful_patterns", []),
        "failed_patterns": knowledge.get("patterns", {}).get("failed_patterns", []),
        "hyperparameter_insights": knowledge.get("hyperparameter_insights", {}),
        "next_experiments": knowledge.get("next_experiments", []),
        "recent_lessons": [exp.get("lesson", "") for exp in knowledge.get("experiences", [])[-3:]]
    }

    log_status("=== 经验知识库指导 ===")
    log_status(f"成功模式: {len(guidance['successful_patterns'])}条")
    log_status(f"失败教训: {len(guidance['failed_patterns'])}条")
    log_status(f"待做实验: {len(guidance['next_experiments'])}条")

    if guidance["next_experiments"]:
        next_exp = guidance["next_experiments"][0]
        log_status(f"推荐优先: [P{next_exp.get('priority', '?')}] {next_exp.get('description', '?')}")

    return guidance


def record_experiment_result(branch, metrics, changes, status, notes=""):
    """记录实验结果到experiment_log.json"""
    exp_log = load_json(EXPERIMENT_LOG, {})

    exp_log[branch] = {
        "timestamp": get_bjt_time_str("%Y-%m-%dT%H:%M:%S"),
        "run_id": get_bjt_time_str(),
        "metrics": metrics,
        "changes": changes,
        "status": status,
        "notes": notes
    }

    save_json(EXPERIMENT_LOG, exp_log)
    log_status(f"实验结果已记录: {branch} => {status}")


def update_experience(run_id, category, change, result, metrics_before, metrics_after, lesson, recommendation=""):
    """更新经验知识库"""
    knowledge = load_json(EXPERIENCE_FILE, {"experiences": [], "patterns": {}, "next_experiments": []})

    # 添加新经验
    new_exp = {
        "id": len(knowledge.get("experiences", [])) + 1,
        "timestamp": get_bjt_time_str("%Y-%m-%dT%H:%M:%S"),
        "run_id": run_id,
        "category": category,
        "change": change,
        "result": result,
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "lesson": lesson,
        "recommendation": recommendation
    }
    knowledge.setdefault("experiences", []).append(new_exp)

    # 如果是成功经验，更新成功模式
    if result == "success" and metrics_after:
        improvement = metrics_after.get("answer_em", 0) - metrics_before.get("answer_em", 0)
        if improvement > 0:
            knowledge.setdefault("patterns", {}).setdefault("successful_patterns", []).append({
                "pattern": change[:50],
                "description": change,
                "effectiveness": "high" if improvement > 3 else "medium",
                "use_when": "类似优化场景"
            })

    # 如果是失败经验，更新失败模式
    if result == "failed":
        knowledge.setdefault("patterns", {}).setdefault("failed_patterns", []).append({
            "pattern": change[:50],
            "failure_reason": lesson,
            "avoid_when": "任何时候"
        })

    # 更新下一步实验建议
    if result == "success":
        knowledge.setdefault("next_experiments", []).insert(0, {
            "priority": 1,
            "description": f"基于{run_id}的成功经验，继续优化: {recommendation}",
            "expected_impact": "持续改善"
        })

    save_json(EXPERIENCE_FILE, knowledge)
    log_status(f"经验已更新: {result} => {lesson[:50]}")


def summarize_all_experiences():
    """总结所有经验，生成进化报告"""
    exp_log = load_json(EXPERIMENT_LOG, {})
    knowledge = load_json(EXPERIENCE_FILE, {"experiences": [], "patterns": {}})

    report = {
        "timestamp": get_bjt_time_str(),
        "evolution_report": True,
        "total_experiments": len(exp_log),
        "total_experiences": len(knowledge.get("experiences", [])),
        "best_metrics": {},
        "improvement_trajectory": [],
        "key_lessons_learned": [],
        "successful_patterns_count": len(knowledge.get("patterns", {}).get("successful_patterns", [])),
        "failed_patterns_count": len(knowledge.get("patterns", {}).get("failed_patterns", [])),
        "recommended_next_steps": knowledge.get("next_experiments", [])[:3]
    }

    # 找到最佳指标
    best_em = 0
    for branch, data in exp_log.items():
        m = data.get("metrics", {})
        em = m.get("answer_em", 0)
        if em > best_em:
            best_em = em
            report["best_metrics"] = {"branch": branch, **m}

        # 记录改进轨迹
        if data.get("status") in ("improved", "completed"):
            report["improvement_trajectory"].append({
                "branch": branch,
                "answer_em": m.get("answer_em", 0),
                "answer_f1": m.get("answer_f1", 0),
                "status": data.get("status")
            })

    # 提取关键教训
    for exp in knowledge.get("experiences", []):
        report["key_lessons_learned"].append({
            "id": exp.get("id"),
            "lesson": exp.get("lesson", "")[:100],
            "result": exp.get("result")
        })

    # 保存进化报告
    report_path = os.path.join(EXPERIMENTS_DIR, "evolution_report.json")
    save_json(report_path, report)

    log_status("=== 进化报告 ===")
    log_status(f"总实验: {report['total_experiments']}次")
    log_status(f"总经验: {report['total_experiences']}条")
    log_status(f"成功模式: {report['successful_patterns_count']}条")
    log_status(f"失败教训: {report['failed_patterns_count']}条")
    log_status(f"最佳Answer EM: {report['best_metrics'].get('answer_em', '?')}%")
    log_status(f"改进轨迹: {len(report['improvement_trajectory'])}步")

    return report


def git_push_if_improved():
    """如果结果改善，git push到北京时间分支"""
    exp_log = load_json(EXPERIMENT_LOG, {})

    # 找到最新的improved结果
    latest_improved = None
    for branch, data in exp_log.items():
        if data.get("status") == "improved":
            latest_improved = (branch, data)

    if not latest_improved:
        log_status("无改善结果，跳过push")
        return False

    branch_name = get_bjt_branch_name()
    log_status(f"准备push到分支: {branch_name}")

    # 检查是否有未提交的更改
    result = subprocess.run(
        ["git", "-C", PROJECT_ROOT, "status", "--porcelain"],
        capture_output=True, text=True, timeout=10
    )
    if not result.stdout.strip():
        log_status("无未提交更改，跳过push")
        return False

    # 获取当前分支
    result = subprocess.run(
        ["git", "-C", PROJECT_ROOT, "rev-parse", "--abbrev-ref", "HEAD"],
        capture_output=True, text=True, timeout=10
    )
    current_branch = result.stdout.strip()

    cmds = [
        ["git", "-C", PROJECT_ROOT, "add", "experiments/"],
        ["git", "-C", PROJECT_ROOT, "commit", "-m",
         f"improve: {latest_improved[1].get('changes', 'optimization')[:80]} "
         f"(Answer EM: {latest_improved[1].get('metrics', {}).get('answer_em', 0)}%, "
         f"Answer F1: {latest_improved[1].get('metrics', {}).get('answer_f1', 0)}%) "
         f"[{branch_name}]"],
        ["git", "-C", PROJECT_ROOT, "push", "origin", f"HEAD:{branch_name}"],
    ]

    for cmd in cmds:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if result.returncode != 0:
            log_status(f"Git失败: {' '.join(cmd)} => {result.stderr[:100]}")
            return False

    log_status(f"成功push到分支: {branch_name}")
    return True


def run_full_pipeline():
    """运行完整pipeline: 图构建→embedding→GNN训练→推理→评估"""
    # 1. 读取经验指导
    guidance = read_experience_for_guidance()

    # 2. 获取当前基线
    exp_log = load_json(EXPERIMENT_LOG, {})
    baseline_metrics = {}
    for branch, data in exp_log.items():
        if data.get("status") in ("improved", "completed"):
            m = data.get("metrics", {})
            if m.get("answer_em", 0) > baseline_metrics.get("answer_em", 0):
                baseline_metrics = m

    branch_name = get_bjt_branch_name()
    log_status(f"=== 开始实验: {branch_name} ===")
    log_status(f"基线: Answer EM={baseline_metrics.get('answer_em', '?')}%")

    # 3. 运行pipeline步骤
    steps = [
        {
            "label": "[1/4] 图构建",
            "cmd": [PYTHON_CMD, "experiments/graph_build.py",
                    "--qa_json", "data/dev.json",
                    "--para_jsonl", "para_with_hyperlink.jsonl",
                    "--para_sqlite", "artifacts/para.sqlite3",
                    "--out_jsonl", "artifacts/graphs_train.jsonl",
                    "--max_nodes", "128", "--max_depth", "4",
                    "--max_paths", "128", "--max_branch", "15",
                    "--neg_per_pos", "5"],
            "timeout": 600
        },
        {
            "label": "[2/4] Embedding预计算",
            "cmd": [PYTHON_CMD, "experiments/precompute_embs.py"],
            "timeout": 600
        },
        {
            "label": "[3/4] GNN训练",
            "cmd": [PYTHON_CMD, "experiments/train_path_gat.py",
                    "--graphs_jsonl", "artifacts/graphs_train.jsonl",
                    "--precomputed_embs", "artifacts/precomputed_embs.pt",
                    "--batch_size", "64", "--epochs", "30", "--lr", "3e-4", "--patience", "8"],
            "timeout": 2400
        },
        {
            "label": "[4/4] 推理与评估",
            "cmd": [PYTHON_CMD, "experiments/run_inference.py"],
            "timeout": 3600
        }
    ]

    for step in steps:
        rc, output = run_command(step["cmd"], step["label"], timeout=step.get("timeout", 1800))
        if rc != 0:
            log_status(f"{step['label']} 失败 (rc={rc})")
            record_experiment_result(
                branch_name,
                metrics={"answer_em": 0, "answer_f1": 0, "sp_em": 0, "sp_f1": 0,
                         "evidence_em": 0, "evidence_f1": 0, "joint_em": 0, "joint_f1": 0},
                changes="pipeline failed",
                status="failed",
                notes=f"{step['label']} failed with rc={rc}"
            )
            update_experience(
                run_id=branch_name,
                category="pipeline",
                change=step["label"],
                result="failed",
                metrics_before=baseline_metrics,
                metrics_after={},
                lesson=f"Pipeline在{step['label']}步骤失败，需要检查错误日志"
            )
            return False

    # 4. 读取评估结果
    metrics = {}
    try:
        # 优先从 eval_metrics.json 读取（由 eval_standalone.py 生成）
        if os.path.exists(EVAL_METRICS_FILE):
            with open(EVAL_METRICS_FILE, "r", encoding="utf-8") as f:
                raw_metrics = json.load(f)
            metrics = {
                "answer_em": raw_metrics.get("em", 0),
                "answer_f1": raw_metrics.get("f1", 0),
                "sp_em": raw_metrics.get("sp_em", 0),
                "sp_f1": raw_metrics.get("sp_f1", 0),
                "evidence_em": raw_metrics.get("evi_em", 0),
                "evidence_f1": raw_metrics.get("evi_f1", 0),
                "joint_em": raw_metrics.get("joint_em", 0),
                "joint_f1": raw_metrics.get("joint_f1", 0),
            }
        else:
            # fallback: 从pipeline日志中提取指标
            with open(PIPELINE_LOG, "r", encoding="utf-8", errors="replace") as f:
                log_content = f.read()

            metrics_match = re.search(r'\{[^}]*"em"[^}]*\}', log_content, re.DOTALL)
            if metrics_match:
                try:
                    raw_metrics = json.loads(metrics_match.group())
                    N = 100
                    metrics = {
                        "answer_em": round(raw_metrics.get("em", 0) / N * 100, 2),
                        "answer_f1": round(raw_metrics.get("f1", 0) / N * 100, 2),
                        "sp_em": round(raw_metrics.get("sp_em", 0) / N * 100, 2),
                        "sp_f1": round(raw_metrics.get("sp_f1", 0) / N * 100, 2),
                    }
                except:
                    pass

            if not metrics:
                log_status("从日志提取指标失败，运行独立评估...")
                eval_cmd = [PYTHON_CMD, "experiments/eval_standalone.py"]
                rc, eval_output = run_command(eval_cmd, "独立评估", timeout=300)
                if rc == 0:
                    eval_metrics = load_json(EVAL_METRICS_FILE, {})
                    metrics = eval_metrics

    except Exception as e:
        log_status(f"读取评估结果异常: {e}")

    # 5. 判断是否改善
    if not metrics:
        metrics = {"answer_em": 0, "answer_f1": 0, "sp_em": 0, "sp_f1": 0,
                   "evidence_em": 0, "evidence_f1": 0, "joint_em": 0, "joint_f1": 0}

    is_improved = metrics.get("answer_em", 0) > baseline_metrics.get("answer_em", 0)
    status = "improved" if is_improved else "completed"

    log_status(f"=== 实验结果: {status} ===")
    log_status(f"Answer EM: {baseline_metrics.get('answer_em', '?')}% -> {metrics.get('answer_em', '?')}%")
    log_status(f"Answer F1: {baseline_metrics.get('answer_f1', '?')}% -> {metrics.get('answer_f1', '?')}%")

    # 6. 记录结果
    record_experiment_result(branch_name, metrics, "full pipeline run", status)

    # 7. 更新经验
    update_experience(
        run_id=branch_name,
        category="pipeline",
        change="full pipeline run",
        result="success" if is_improved else "no_improvement",
        metrics_before=baseline_metrics,
        metrics_after=metrics,
        lesson=f"Answer EM {'改善' if is_improved else '未改善'}: "
               f"{baseline_metrics.get('answer_em', 0)}% -> {metrics.get('answer_em', 0)}%",
        recommendation="继续优化推理参数" if is_improved else "尝试不同的优化方向"
    )

    # 8. 总结经验
    summarize_all_experiences()

    # 9. 如果改善，git push
    if is_improved:
        git_push_if_improved()

    return is_improved


def run_inference_only():
    """仅运行推理+评估+总结+push"""
    guidance = read_experience_for_guidance()

    exp_log = load_json(EXPERIMENT_LOG, {})
    baseline_metrics = {}
    for branch, data in exp_log.items():
        if data.get("status") in ("improved", "completed"):
            m = data.get("metrics", {})
            if m.get("answer_em", 0) > baseline_metrics.get("answer_em", 0):
                baseline_metrics = m

    branch_name = get_bjt_branch_name()
    log_status(f"=== 仅推理: {branch_name} ===")

    rc, output = run_command(
        [PYTHON_CMD, "experiments/run_inference.py"],
        "推理与评估",
        timeout=3600
    )

    if rc != 0:
        record_experiment_result(branch_name,
            {"answer_em": 0, "answer_f1": 0, "sp_em": 0, "sp_f1": 0,
             "evidence_em": 0, "evidence_f1": 0, "joint_em": 0, "joint_f1": 0},
            "inference only", "failed", f"rc={rc}")
        return False

    # 读取结果
    metrics = {}
    try:
        with open(PIPELINE_LOG, "r", encoding="utf-8", errors="replace") as f:
            log_content = f.read()
        metrics_match = re.search(r'\{[^}]*"em"[^}]*\}', log_content, re.DOTALL)
        if metrics_match:
            raw_metrics = json.loads(metrics_match.group())
            N = 100
            metrics = {
                "answer_em": round(raw_metrics.get("em", 0) / N * 100, 2),
                "answer_f1": round(raw_metrics.get("f1", 0) / N * 100, 2),
                "sp_em": round(raw_metrics.get("sp_em", 0) / N * 100, 2),
                "sp_f1": round(raw_metrics.get("sp_f1", 0) / N * 100, 2),
            }
    except:
        pass

    is_improved = metrics.get("answer_em", 0) > baseline_metrics.get("answer_em", 0)
    status = "improved" if is_improved else "completed"

    record_experiment_result(branch_name, metrics, "inference only", status)
    update_experience(
        run_id=branch_name, category="inference", change="inference only run",
        result="success" if is_improved else "no_improvement",
        metrics_before=baseline_metrics, metrics_after=metrics,
        lesson=f"推理结果: Answer EM {metrics.get('answer_em', 0)}%"
    )
    summarize_all_experiences()

    if is_improved:
        git_push_if_improved()

    return is_improved


if __name__ == "__main__":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

    if len(sys.argv) > 1:
        mode = sys.argv[1]
        if mode == "--inference":
            run_inference_only()
        elif mode == "--summary":
            summarize_all_experiences()
        elif mode == "--push":
            git_push_if_improved()
        else:
            print(f"未知模式: {mode}")
            print("用法: python evolution_runner.py [--inference|--summary|--push]")
    else:
        run_full_pipeline()
