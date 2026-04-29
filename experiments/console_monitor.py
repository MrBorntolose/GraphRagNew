"""
控制台监控脚本 - 每10分钟抓取实验进程的最后50字符写入txt
用法: python console_monitor.py
功能:
  1. 监控 run_inference.py 等实验脚本的输出日志
  2. 每10分钟抓取最后50字符写入 console_status.txt
  3. 如果结果改善则触发 git push (分支名为北京时间)
"""

import os
import sys
import time
import json
import subprocess
from datetime import datetime, timezone, timedelta

# 北京时间 UTC+8
BJT = timezone(timedelta(hours=8))

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPERIMENTS_DIR = os.path.join(PROJECT_ROOT, "experiments")
STATUS_FILE = os.path.join(EXPERIMENTS_DIR, "console_status.txt")
LOG_FILE = os.path.join(EXPERIMENTS_DIR, "pipeline_output.log")
EXPERIMENT_LOG = os.path.join(EXPERIMENTS_DIR, "experiment_log.json")
EXPERIENCE_FILE = os.path.join(EXPERIMENTS_DIR, "experience_knowledge.json")

MONITOR_INTERVAL = 600  # 10分钟 = 600秒


def get_bjt_time_str(fmt="%Y%m%d_%H%M%S"):
    """获取北京时间字符串"""
    return datetime.now(BJT).strftime(fmt)


def get_bjt_branch_name():
    """生成北京时间分支名: opt-YYYYMMDD-HHMM"""
    return f"opt-{get_bjt_time_str('%Y%m%d-%H%M')}"


def tail_file(filepath, n_chars=50):
    """读取文件最后n个字符"""
    try:
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - n_chars * 3))
            raw = f.read()
            return raw[-n_chars:].strip()
    except FileNotFoundError:
        return "[日志文件不存在]"
    except Exception as e:
        return f"[读取错误: {e}]"


def get_running_python_processes():
    """获取正在运行的Python进程信息"""
    try:
        result = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq python.exe", "/FO", "CSV"],
            capture_output=True, text=True, timeout=10
        )
        lines = result.stdout.strip().split('\n')
        processes = []
        for line in lines[1:]:  # 跳过表头
            if line.strip():
                parts = line.strip('"').split('","')
                if len(parts) >= 2:
                    processes.append({"name": parts[0], "pid": parts[1]})
        return processes
    except Exception as e:
        return [{"error": str(e)}]


def check_ollama_status():
    """检查Ollama服务是否运行"""
    try:
        result = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq ollama*", "/FO", "CSV"],
            capture_output=True, text=True, timeout=10
        )
        return "ollama" in result.stdout.lower()
    except:
        return False


def write_status(content):
    """追加写入状态文件"""
    timestamp = get_bjt_time_str("%Y-%m-%d %H:%M:%S")
    with open(STATUS_FILE, "a", encoding="utf-8") as f:
        f.write(f"\n[{timestamp}] {content}\n")


def summarize_experience():
    """
    总结经验 - 读取所有实验日志和经验知识库，生成新的经验总结
    """
    try:
        # 读取实验日志
        with open(EXPERIMENT_LOG, "r", encoding="utf-8") as f:
            exp_log = json.load(f)

        # 读取经验知识库
        with open(EXPERIENCE_FILE, "r", encoding="utf-8") as f:
            knowledge = json.load(f)

        # 分析所有实验结果
        improvements = []
        failures = []
        for branch, data in exp_log.items():
            if data.get("status") == "improved":
                improvements.append({
                    "branch": branch,
                    "changes": data.get("changes", ""),
                    "metrics": data.get("metrics", {}),
                    "notes": data.get("notes", "")
                })
            elif data.get("status") == "failed":
                failures.append({
                    "branch": branch,
                    "changes": data.get("changes", ""),
                    "notes": data.get("notes", "")
                })

        # 生成经验总结
        summary = {
            "timestamp": get_bjt_time_str(),
            "total_experiments": len(exp_log),
            "improvements_count": len(improvements),
            "failures_count": len(failures),
            "best_metrics": {},
            "key_lessons": [],
            "next_actions": []
        }

        # 找到最佳指标
        best_answer_em = 0
        best_answer_f1 = 0
        for branch, data in exp_log.items():
            m = data.get("metrics", {})
            if m.get("answer_em", 0) > best_answer_em:
                best_answer_em = m["answer_em"]
                best_answer_f1 = m.get("answer_f1", 0)
                summary["best_metrics"] = {
                    "branch": branch,
                    "answer_em": best_answer_em,
                    "answer_f1": best_answer_f1,
                    "sp_em": m.get("sp_em", 0),
                    "sp_f1": m.get("sp_f1", 0)
                }

        # 从失败中提取教训
        for fail in failures:
            summary["key_lessons"].append(f"[FAIL] {fail['branch']}: {fail['notes']}")

        # 从成功中提取经验
        for imp in improvements:
            summary["key_lessons"].append(f"[OK] {imp['branch']}: {imp['changes']}")

        # 从经验知识库中提取下一步行动
        for exp in knowledge.get("next_experiments", []):
            summary["next_actions"].append(f"[P{exp['priority']}] {exp['description']}")

        # 更新经验知识库的patterns (去重)
        patterns = knowledge.get("patterns", {})
        existing_descs = set(p.get("description", "") for p in patterns.get("successful_patterns", []))
        if improvements and len(patterns.get("successful_patterns", [])) < 5:
            for imp in improvements[-2:]:  # 最近2个成功经验
                if imp["changes"] not in existing_descs:  # 避免重复
                    patterns.setdefault("successful_patterns", []).append({
                        "pattern": imp["changes"][:50],
                        "description": imp["changes"],
                        "effectiveness": "high",
                        "use_when": "类似优化场景"
                    })

        # 保存更新后的经验知识库
        with open(EXPERIENCE_FILE, "w", encoding="utf-8") as f:
            json.dump(knowledge, f, ensure_ascii=False, indent=2)

        return summary

    except Exception as e:
        return {"error": str(e), "timestamp": get_bjt_time_str()}


def git_push_if_improved():
    """
    检查最新结果是否改善，如果是则git push
    分支名使用北京时间
    """
    try:
        # 读取实验日志
        with open(EXPERIMENT_LOG, "r", encoding="utf-8") as f:
            exp_log = json.load(f)

        # 找到最新的improved结果
        latest_improved = None
        for branch, data in exp_log.items():
            if data.get("status") == "improved":
                latest_improved = (branch, data)

        if not latest_improved:
            write_status("无改善结果，跳过push")
            return False

        # 检查是否已经push过（通过分支名判断）
        branch_name = get_bjt_branch_name()
        result = subprocess.run(
            ["git", "-C", PROJECT_ROOT, "branch", "--list", branch_name],
            capture_output=True, text=True, timeout=10
        )
        if branch_name in result.stdout:
            write_status(f"分支 {branch_name} 已存在，跳过push")
            return False

        # 创建新分支并push（不切换当前分支）
        cmds = [
            ["git", "-C", PROJECT_ROOT, "add", "experiments/"],
            ["git", "-C", PROJECT_ROOT, "commit", "-m",
             f"improve: {latest_improved[1].get('changes', 'optimization')} "
             f"(Answer EM: {latest_improved[1].get('metrics', {}).get('answer_em', 0)}%, "
             f"Answer F1: {latest_improved[1].get('metrics', {}).get('answer_f1', 0)}%)"],
            ["git", "-C", PROJECT_ROOT, "push", "origin", f"HEAD:{branch_name}"],
        ]

        for cmd in cmds:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if result.returncode != 0:
                write_status(f"Git命令失败: {' '.join(cmd)} => {result.stderr[:100]}")
                return False

        write_status(f"成功push到分支: {branch_name}")
        return True

    except Exception as e:
        write_status(f"Git push失败: {e}")
        return False


def monitor_loop():
    """主监控循环"""
    write_status("=" * 50)
    write_status("控制台监控启动")
    write_status(f"监控间隔: {MONITOR_INTERVAL}秒 (10分钟)")
    write_status(f"项目路径: {PROJECT_ROOT}")
    write_status("=" * 50)

    cycle = 0
    while True:
        try:
            cycle += 1
            timestamp = get_bjt_time_str("%Y-%m-%d %H:%M:%S")

            # 1. 获取日志文件最后50字符
            log_tail = tail_file(LOG_FILE, 50)

            # 2. 获取Python进程状态
            py_procs = get_running_python_processes()
            py_count = len([p for p in py_procs if "error" not in p])

            # 3. 检查Ollama状态
            ollama_ok = check_ollama_status()

            # 4. 组合状态信息
            status_line = (
                f"Cycle#{cycle} | "
                f"Python进程: {py_count} | "
                f"Ollama: {'运行中' if ollama_ok else '未运行'} | "
                f"日志尾部: ...{log_tail[-50:]}"
            )
            write_status(status_line)

            # 5. 每3个周期(30分钟)做一次经验总结
            if cycle % 3 == 0:
                summary = summarize_experience()
                write_status(f"经验总结: 实验{summary.get('total_experiments', '?')}次, "
                           f"成功{summary.get('improvements_count', '?')}次, "
                           f"失败{summary.get('failures_count', '?')}次 | "
                           f"最佳Answer EM: {summary.get('best_metrics', {}).get('answer_em', '?')}%")

            # 6. 每6个周期(1小时)尝试git push
            if cycle % 6 == 0:
                pushed = git_push_if_improved()
                if pushed:
                    write_status("结果已改善并push!")

        except KeyboardInterrupt:
            write_status("监控被用户中断")
            break
        except Exception as e:
            write_status(f"监控异常: {e}")

        time.sleep(MONITOR_INTERVAL)


if __name__ == "__main__":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

    if len(sys.argv) > 1 and sys.argv[1] == "--once":
        # 单次运行模式（用于测试）
        log_tail = tail_file(LOG_FILE, 50)
        py_procs = get_running_python_processes()
        ollama_ok = check_ollama_status()
        status_line = (
            f"[单次检查] | "
            f"Python进程: {len([p for p in py_procs if 'error' not in p])} | "
            f"Ollama: {'运行中' if ollama_ok else '未运行'} | "
            f"日志尾部: ...{log_tail[-50:]}"
        )
        write_status(status_line)
        print(f"日志尾部: ...{log_tail}")
        print(f"Python进程数: {len([p for p in py_procs if 'error' not in p])}")
        print(f"Ollama状态: {'运行中' if ollama_ok else '未运行'}")
        summary = summarize_experience()
        print(f"经验总结: {json.dumps(summary, ensure_ascii=False, indent=2)}")
    else:
        monitor_loop()
