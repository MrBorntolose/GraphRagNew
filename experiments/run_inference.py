import json
import torch
import torch.nn.functional as F
import sqlite3
import os
import sys
import random
import re
import string
import time  # 🌟 opt-v3: 用于 Ollama 调用间隔
from collections import Counter

# 🌟 opt-v3: 强制离线模式，防止模型加载时尝试联网
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# 环境路径配置
this_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(this_dir)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from sentence_transformers import SentenceTransformer
from experiments.train_path_gat import PathScorer
from experiments.graph_build import build_graph_for_sample
from experiments.ollama_client import OllamaConfig, ollama_chat_json


# ==========================================
# 1. 官方评测逻辑
# ==========================================
def normalize_answer(s):
    def remove_articles(text): return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text): return ' '.join(text.split())

    def remove_punc(text): return ''.join(ch for ch in text if ch not in set(string.punctuation))

    def lower(text): return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(str(s)))))


def f1_score(prediction, ground_truth):
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)
    if normalized_prediction in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return 0, 0, 0
    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0: return 0, 0, 0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    return (2 * precision * recall) / (precision + recall), precision, recall


def evaluate_in_memory(prediction, gold_list):
    metrics = {k: 0.0 for k in ['em', 'f1', 'prec', 'recall', 'sp_em', 'sp_f1', 'sp_prec', 'sp_recall']}
    N = len(gold_list)
    for dp in gold_list:
        qid = dp['_id']
        if qid in prediction['answer']:
            pred_ans, gold_ans = prediction['answer'][qid], dp['answer']
            if normalize_answer(pred_ans) == normalize_answer(gold_ans): metrics['em'] += 1
            f, p, r = f1_score(pred_ans, gold_ans)
            metrics['f1'] += f;
            metrics['prec'] += p;
            metrics['recall'] += r

        if qid in prediction['sp']:
            pred_sp = set(map(tuple, prediction['sp'][qid]))
            gold_sp = set(map(tuple, dp.get('supporting_facts', [])))
            tp = len(pred_sp & gold_sp)
            fp = len(pred_sp - gold_sp)
            fn = len(gold_sp - pred_sp)
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            metrics['sp_f1'] += (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            metrics['sp_em'] += 1.0 if (fp + fn == 0) else 0.0
            metrics['sp_prec'] += prec;
            metrics['sp_recall'] += rec

    print("\n" + "=" * 55 + "\n [SOTA Evaluation Metrics]\n" + "=" * 55)
    print(json.dumps({k: round(v / N * 100, 2) for k, v in metrics.items()}, indent=4))


# ==========================================
# 2. 推理核心逻辑
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 🌟 opt-v3: 不再实时编码，改为加载预计算 embedding（与训练时一致）
# embedder = SentenceTransformer('BAAI/bge-small-en-v1.5').to(device)  # 旧方式：实时编码
PRECOMPUTED_EMBS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "artifacts", "precomputed_embs.pt")
TEXT2EMB = None
_NORM_KEY_MAP = None


def _load_precomputed_embs():
    global TEXT2EMB
    if TEXT2EMB is None:
        print("Loading precomputed embeddings...")
        try:
            TEXT2EMB = torch.load(PRECOMPUTED_EMBS_PATH, map_location="cpu", weights_only=True)
        except Exception:
            TEXT2EMB = torch.load(PRECOMPUTED_EMBS_PATH, map_location="cpu")
        print(f"Loaded {len(TEXT2EMB)} precomputed embeddings.")
    return TEXT2EMB


def _get_norm_key_map():
    global _NORM_KEY_MAP
    if _NORM_KEY_MAP is None:
        emb_dict = _load_precomputed_embs()
        _NORM_KEY_MAP = {}
        for k in emb_dict:
            nk = " ".join(k.strip().lower().replace("_", " ").split())
            _NORM_KEY_MAP[nk] = emb_dict[k]
    return _NORM_KEY_MAP


def _get_emb_for_text(text):
    emb_dict = _load_precomputed_embs()
    emb = emb_dict.get(text, None)
    if emb is None:
        nk = " ".join(text.strip().lower().replace("_", " ").split())
        norm_map = _get_norm_key_map()
        emb = norm_map.get(nk, None)
        if emb is None:
            return torch.zeros((1, 384), device=device)
    return emb.unsqueeze(0).to(device)


def _get_emb_batch(texts):
    emb_dict = _load_precomputed_embs()
    norm_map = _get_norm_key_map()
    results = []
    for t in texts:
        emb = emb_dict.get(t, None)
        if emb is None:
            nk = " ".join(t.strip().lower().replace("_", " ").split())
            emb = norm_map.get(nk, None)
        if emb is None:
            results.append(torch.zeros(384))
        else:
            results.append(emb)
    return torch.stack(results).to(device)


def run_inference():
    random.seed(42)

    MODEL_PATH = os.path.join(root_dir, "artifacts", "path_gat.pt")
    SQLITE_PATH = os.path.join(root_dir, "artifacts", "para.sqlite3")
    QA_JSON = os.path.join(root_dir, "data", "dev.json")
    PARA_JSONL = os.path.join(root_dir, "para_with_hyperlink.jsonl")

    ckpt = torch.load(MODEL_PATH, map_location=device)
    model = PathScorer(ckpt["cfg"]["emb_dim"], ckpt["cfg"]["hidden_dim"], ckpt["cfg"]["heads"], 0).to(device)
    model.load_state_dict(ckpt["model"]);
    model.eval()

    conn = sqlite3.connect(SQLITE_PATH)
    with open(QA_JSON, "r", encoding="utf-8") as f:
        samples = json.load(f)

    test_samples = samples[:100]
    results = {"answer": {}, "sp": {}, "evidence": {}}

    # 🌟 opt-v3: Temperature=0.3（0.1太低导致Ollama不稳定），增加超时
    ollama_cfg = OllamaConfig(model="qwen3:8b", temperature=0.3)

    # 🌟 opt-v3: 加载预计算 embedding
    _load_precomputed_embs()

    for i, s in enumerate(test_samples):
        qid, q_text = s["_id"], s["question"]
        try:
            graph = build_graph_for_sample(s, PARA_JSONL, conn, random.Random(42), max_nodes=128)
            node_titles = [graph.node_titles.get(n, n) for n in graph.nodes]

            # 🌟 opt-v3: 使用预计算 embedding（与训练时一致），而非实时编码
            x = _get_emb_batch(node_titles)
            q_emb = _get_emb_for_text(q_text)
            rel_list = list(set([str(e.get("rel", "hyperlink")) for e in graph.edges] + ["self_loop"]))
            rel_map = {r: v for r, v in zip(rel_list, _get_emb_batch(rel_list))}

            edges, e_attrs = [], []
            id2l = {n: idx for idx, n in enumerate(graph.nodes)}
            for e in graph.edges:
                if e["src"] in id2l and e["dst"] in id2l:
                    u, v = id2l[e["src"]], id2l[e["dst"]]
                    edges.extend([[u, v], [v, u]]);
                    e_attrs.extend([rel_map.get(e.get("rel", "hyperlink"))] * 2)
            for j in range(len(graph.nodes)):
                edges.append([j, j]);
                e_attrs.append(rel_map["self_loop"])

            valid_sp_map = {}
            # 🌟 优化: 构建 title -> [(sent_idx, sent_text)] 映射，用于 SP 兜底
            title_to_sents = {}
            for ctx in s.get("context", []):
                title, sentences = ctx[0], ctx[1]
                title_to_sents[title] = sentences

            if graph.paths and edges:
                p_nodes = [[id2l[n] for n in p["nodes"] if n in id2l] for p in graph.paths if
                           [id2l[n] for n in p["nodes"] if n in id2l]]
                max_p = max(len(p) for p in p_nodes)
                p_tensor = torch.zeros((len(p_nodes), max_p), dtype=torch.long, device=device)
                p_mask = torch.zeros((len(p_nodes), max_p), device=device)
                for j, p in enumerate(p_nodes):
                    p_tensor[j, :len(p)] = torch.tensor(p);
                    p_mask[j, :len(p)] = 1.0

                with torch.no_grad():
                    logits = model(x, torch.tensor(edges, device=device).t(), torch.stack(e_attrs),
                                   p_tensor, p_mask, q_emb.expand(len(p_nodes), -1), q_emb.expand(len(graph.nodes), -1))
                    scores = torch.sigmoid(logits).tolist()

                for j, score in enumerate(scores): graph.paths[j]["score"] = score
                graph.paths.sort(key=lambda p_obj: p_obj.get("score", 0), reverse=True)

                # 🌟 优化: 使用 Top-7 路径，增加召回率
                top_paths = graph.paths[:7]
                best_path = graph.paths[0]

                context_parts = ["[Numbered Wikipedia Document Excerpts]:"]
                retrieved_titles = set([graph.node_titles.get(n, str(n)) for p in top_paths for n in p['nodes']])

                for ctx in s.get("context", []):
                    title, sentences = ctx[0], ctx[1]
                    if title in retrieved_titles:
                        for idx, sent in enumerate(sentences):
                            sent_id = f"[{title}::{idx}]"
                            context_parts.append(f"{sent_id} {sent}")
                            valid_sp_map[sent_id] = (title, idx)
                context = "\n".join(context_parts)
            else:
                context, best_path = "No valid path found", {"nodes": []}

            # 🌟 opt-v3: 强化英文约束 prompt，要求极简答案 + evidence 三元组
            system_msg = (
                "You are a QA system. Respond ONLY in English. "
                "Give SHORT, EXACT answers: a name, date, yes/no, or place. "
                "Never explain in the answer field. Never use Chinese. "
                "Output valid JSON only."
            )
            prompt = (
                f"Answer the question based on these documents.\n"
                f"RULES: Answer in ENGLISH. Give ONLY the exact entity name, date, yes/no. No sentences.\n"
                f"For evidence_ids, list the document IDs [Title::sentence_number] that support your answer.\n"
                f"Output JSON: {{\"answer\": \"...\", \"reasoning\": \"...\", \"evidence_ids\": [\"[Title::0]\"]}}\n\n"
                f"Documents:\n{context}\n\n"
                f"Question: {q_text}\n"
            )

            # 🌟 opt-v3: 单次调用 + sleep 间隔防止 Ollama 崩溃
            resp = ollama_chat_json(
                [{"role": "system", "content": system_msg}, {"role": "user", "content": prompt}],
                cfg=ollama_cfg,
                timeout_s=150,  # 🌟 opt-v3: 增加超时到150秒
                max_retries=3   # 🌟 opt-v3: 增加重试次数
            )
            time.sleep(2)  # 🌟 opt-v3: 每次调用后sleep 2秒，防止Ollama崩溃
            best_ans = resp.get("answer", "Unknown")
            best_resp = resp

            # 🌟 opt-v3: 中文回答过滤 — 如果检测到中文，重新调用一次
            if re.search(r'[\u4e00-\u9fff]', str(best_ans)):
                # 二次尝试，更强的英文约束
                retry_prompt = (
                    f"ANSWER IN ENGLISH ONLY. No Chinese.\n"
                    f"Question: {q_text}\n"
                    f"Documents:\n{context}\n"
                    f'JSON: {{"answer": "ENGLISH ANSWER ONLY", "reasoning": "...", "evidence_ids": [...]}}\n'
                )
                best_resp = ollama_chat_json(
                    [{"role": "system", "content": "You MUST answer in English only. No Chinese ever."}, {"role": "user", "content": retry_prompt}],
                    cfg=ollama_cfg,
                    timeout_s=150,
                    max_retries=2
                )
                time.sleep(2)  # 🌟 opt-v3: sleep 防止崩溃
                best_ans = best_resp.get("answer", "Unknown")
                if re.search(r'[\u4e00-\u9fff]', str(best_ans)):
                    best_ans = "Unknown"

            # 🌟 优化: 清理冗长回答 — 如果答案包含句子，截取第一个实体
            if len(best_ans) > 60 and best_ans not in ("Unknown", "Error"):
                # 尝试提取第一个看起来像实体的部分
                parts = best_ans.split('.')[0].split(',')[0].strip()
                if len(parts) > 3:
                    best_ans = parts

            results["answer"][qid] = best_ans

            # 🌟 opt-v3: 改进 SP 提取 — 多策略匹配
            sp_results = set()
            evidence_ids = best_resp.get("evidence_ids", [])
            if isinstance(evidence_ids, list):
                for eid in evidence_ids:
                    clean_eid = str(eid).strip(' "\'')
                    # 策略1: 精确匹配
                    if clean_eid in valid_sp_map:
                        sp_results.add(valid_sp_map[clean_eid])
                    else:
                        # 策略2: 宽松匹配 — 尝试从 eid 中提取 title::idx 格式
                        m = re.match(r'\[(.+)::(\d+)\]', clean_eid)
                        if m:
                            t, idx = m.group(1), int(m.group(2))
                            # 尝试模糊匹配标题
                            for valid_key, sp_val in valid_sp_map.items():
                                if t in valid_key or valid_key.startswith(f"[{t}"):
                                    sp_results.add(sp_val)
                                    break

            # 改进兜底: 使用 top_paths 中节点的 supporting facts，按路径分数加权选择句子
            if not sp_results:
                for p in top_paths[:3]:
                    path_score = p.get("score", 0)
                    for n in p.get("nodes", []):
                        title = graph.node_titles.get(n, str(n))
                        if title in title_to_sents:
                            for sent_idx in range(min(2, len(title_to_sents[title]))):
                                sp_results.add((title, sent_idx))

            results["sp"][qid] = [list(item) for item in sp_results]

            # Evidence 格式: gold 是 [title, relation, entity] 三元组
            # 策略: 从图的边中提取关系三元组，用 anchor text 的简化形式作为关系
            evidence_results = []
            for title, sent_idx in sp_results:
                if title in title_to_sents and sent_idx < len(title_to_sents[title]):
                    found_relation = False
                    for e in graph.edges:
                        if e.get("src") == title:
                            target = e.get("dst", "")
                            anchor = e.get("anchor", "")
                            if anchor:
                                anchor_clean = anchor.strip().lower()
                                anchor_clean = re.sub(r'^(the |a |an )+', '', anchor_clean)
                                anchor_clean = "_".join(anchor_clean.split()[:3])
                                evidence_results.append([title, anchor_clean, target])
                                found_relation = True
                                break
                    if not found_relation:
                        evidence_results.append([title, "related_to", title])

            results["evidence"][qid] = evidence_results

            print(f"[{i + 1}/{len(test_samples)}] Q: {q_text[:35]}...")
            print(f"   => Answer: {best_ans} | SP hits: {len(sp_results)} | Evidence: {len(evidence_results)}\n")

        except Exception as e:
            print(f"Error at {qid}: {e}");
            results["answer"][qid] = "Error";
            results["sp"][qid] = []
            results["evidence"][qid] = []

    # Save predictions to file
    pred_path = os.path.join(root_dir, "artifacts", "predictions.json")
    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Predictions saved to {pred_path}")

    evaluate_in_memory(results, test_samples)


if __name__ == "__main__":
    import sys
    import io
    # Fix Windows GBK encoding issues
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

    # Tee output to log file for console_monitor.py to capture
    _log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipeline_output.log")
    _log_file = open(_log_path, "a", encoding="utf-8", errors="replace")
    _orig_stdout = sys.stdout
    _orig_stderr = sys.stderr

    class TeeWriter:
        def __init__(self, stream, log):
            self.stream = stream
            self.log = log
        def write(self, data):
            self.stream.write(data)
            self.log.write(data)
            self.log.flush()
        def flush(self):
            self.stream.flush()
            self.log.flush()
        def isatty(self):
            return self.stream.isatty()
        def fileno(self):
            return self.stream.fileno()
        @property
        def encoding(self):
            return self.stream.encoding

    sys.stdout = TeeWriter(_orig_stdout, _log_file)
    sys.stderr = TeeWriter(_orig_stderr, _log_file)

    try:
        run_inference()
    finally:
        sys.stdout = _orig_stdout
        sys.stderr = _orig_stderr
        _log_file.close()