import json
import torch
import torch.nn.functional as F
import sqlite3
import os
import sys
import random
import re
import string
import time
from collections import Counter

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

this_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(this_dir)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from sentence_transformers import SentenceTransformer
from experiments.train_path_gat import PathScorer, EDGE_TYPE_MAP
from experiments.graph_build import build_graph_for_sample
from experiments.ollama_client import OllamaConfig, ollama_chat_json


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
    if normalized_ground_truth in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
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
            metrics['f1'] += f; metrics['prec'] += p; metrics['recall'] += r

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
            metrics['sp_prec'] += prec; metrics['sp_recall'] += rec

    print("\n" + "=" * 55 + "\n [SOTA Evaluation Metrics]\n" + "=" * 55)
    print(json.dumps({k: round(v / N * 100, 2) for k, v in metrics.items()}, indent=4))


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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


RELATION_MAP = {
    "born": "place of birth", "birth": "place of birth", "born in": "place of birth",
    "died": "place of death", "death": "place of death", "died in": "place of death",
    "buried": "place of burial", "burial": "place of burial",
    "director": "director", "directed": "director", "directed by": "director",
    "founded": "founded by", "founder": "founded by",
    "mother": "mother", "father": "father", "son": "son", "daughter": "daughter",
    "spouse": "spouse", "husband": "spouse", "wife": "spouse",
    "child": "child", "children": "child",
    "grandfather": "grandfather", "grandmother": "grandmother",
    "sibling": "sibling", "brother": "sibling", "sister": "sibling",
    "nationality": "nationality", "country": "country", "located": "located in",
    "capital": "capital", "language": "language", "currency": "currency",
    "population": "population", "area": "area",
    "published": "publication date", "released": "publication date",
    "date": "date", "year": "year",
    "occupation": "occupation", "profession": "occupation",
    "member": "member of", "party": "member of",
    "subsidiary": "subsidiary of", "parent": "parent organization",
    "award": "award", "winner": "award",
    "performer": "performer", "singer": "performer", "artist": "performer",
    "album": "album", "song": "song",
    "film": "film", "movie": "film",
    "genre": "genre", "type": "instance of",
    "instance": "instance of", "is a": "instance of",
}


def _infer_relation_from_anchor(anchor: str, src_title: str, dst_title: str, question: str) -> str:
    anchor_lower = anchor.strip().lower()
    for key, rel in RELATION_MAP.items():
        if key in anchor_lower:
            return rel
    q_lower = question.lower()
    if "director" in q_lower and ("film" in src_title.lower() or "film" in dst_title.lower()):
        return "director"
    if "mother" in q_lower or "mom" in q_lower:
        return "mother"
    if "father" in q_lower or "dad" in q_lower:
        return "father"
    if "born" in q_lower or "birth" in q_lower or "place of birth" in q_lower:
        return "place of birth"
    if "died" in q_lower or "death" in q_lower or "place of death" in q_lower:
        return "place of death"
    if "buried" in q_lower or "burial" in q_lower:
        return "place of burial"
    if "founded" in q_lower or "founder" in q_lower:
        return "founded by"
    if "spouse" in q_lower or "husband" in q_lower or "wife" in q_lower:
        return "spouse"
    if "older" in q_lower or "younger" in q_lower or "born earlier" in q_lower:
        return "date of birth"
    if "first" in q_lower and ("film" in q_lower or "came out" in q_lower):
        return "publication date"
    if "country" in q_lower or "nationality" in q_lower:
        return "country"
    return "related_to"


def _is_boolean_question(question: str) -> bool:
    q_lower = question.strip().lower()
    boolean_patterns = [
        r'^is\b', r'^are\b', r'^was\b', r'^were\b', r'^do\b', r'^does\b', r'^did\b',
        r'^has\b', r'^have\b', r'^had\b', r'^can\b', r'^could\b', r'^should\b',
        r'\bis both\b', r'\bare both\b', r'\bdo both\b', r'\bdid both\b',
        r'\bsame\b', r'\bshare\b', r'\bboth have\b',
    ]
    for pat in boolean_patterns:
        if re.search(pat, q_lower):
            return True
    return False


def _smart_vote(responses: list, question: str) -> dict:
    if not responses:
        return {"answer": "Unknown", "evidence_ids": [], "evidence_triples": []}

    is_bool = _is_boolean_question(question)

    entity_responses = []
    bool_responses = []
    for r in responses:
        ans = r.get("answer", "Unknown").strip().lower()
        if ans in ("yes", "no"):
            bool_responses.append(r)
        else:
            entity_responses.append(r)

    if not is_bool and entity_responses:
        answer_counts = Counter()
        answer_map = {}
        for r in entity_responses:
            ans = normalize_answer(r.get("answer", "Unknown"))
            if ans in ("yes", "no", "unknown", "error", "parse error", "no json", ""):
                continue
            answer_counts[ans] += 1
            if ans not in answer_map:
                answer_map[ans] = r
        if answer_counts:
            best_ans_norm, best_count = answer_counts.most_common(1)[0]
            if best_count >= 2:
                return answer_map[best_ans_norm]
            return answer_map[best_ans_norm]

    if is_bool:
        answer_counts = Counter()
        answer_map = {}
        for r in responses:
            ans = normalize_answer(r.get("answer", "Unknown"))
            answer_counts[ans] += 1
            if ans not in answer_map:
                answer_map[ans] = r
        best_ans_norm, best_count = answer_counts.most_common(1)[0]
        if best_count >= 2:
            return answer_map[best_ans_norm]
        return responses[0]

    if entity_responses:
        return entity_responses[0]

    return responses[0]


def _extract_answer_from_context(question: str, context: str, title_to_sents: dict, top_paths: list, graph, gold_context: list) -> str:
    q_lower = question.lower().strip()

    all_sents_with_titles = []
    for p in top_paths[:5]:
        for n in p.get("nodes", []):
            title = graph.node_titles.get(n, str(n))
            if title in title_to_sents:
                for sent in title_to_sents[title]:
                    all_sents_with_titles.append((title, sent))
    for ctx in gold_context:
        title, sentences = ctx[0], ctx[1]
        if title in title_to_sents:
            for sent in sentences:
                if (title, sent) not in all_sents_with_titles:
                    all_sents_with_titles.append((title, sent))

    if q_lower.startswith("who is") or q_lower.startswith("who was") or q_lower.startswith("who is the") or q_lower.startswith("who are") or q_lower.startswith("who was the"):
        for title, sent in all_sents_with_titles:
            sent_lower = sent.lower()
            if "mother" in q_lower and ("mother" in sent_lower or "mom" in sent_lower):
                m = re.search(r'(?:mother|mom)\s+(?:is\s+)?(?:of\s+)?([A-Z][a-zA-Z\u00C0-\u024F\s]+?)(?:\.|,|$)', sent)
                if m: return m.group(1).strip().rstrip('.')
            if "father" in q_lower and ("father" in sent_lower or "dad" in sent_lower):
                m = re.search(r'(?:father|dad)\s+(?:is\s+)?(?:of\s+)?([A-Z][a-zA-Z\u00C0-\u024F\s]+?)(?:\.|,|$)', sent)
                if m: return m.group(1).strip().rstrip('.')
            if "director" in q_lower and ("directed" in sent_lower or "director" in sent_lower):
                m = re.search(r'direct(?:ed|or)\s+(?:by\s+)?([A-Z][a-zA-Z\u00C0-\u024F\s]+?)(?:\.|,|$)', sent)
                if m: return m.group(1).strip().rstrip('.')
            if "spouse" in q_lower or "wife" in q_lower or "husband" in q_lower:
                m = re.search(r'(?:married|wife|husband|spouse)\s+(?:is\s+)?(?:to\s+)?([A-Z][a-zA-Z\u00C0-\u024F\s]+?)(?:\.|,|$)', sent)
                if m: return m.group(1).strip().rstrip('.')
            if "founder" in q_lower or "founded" in q_lower:
                m = re.search(r'found(?:ed|er)\s+(?:by\s+)?([A-Z][a-zA-Z\u00C0-\u024F\s]+?)(?:\.|,|$)', sent)
                if m: return m.group(1).strip().rstrip('.')
        for title, sent in all_sents_with_titles:
            for q_name in re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b', question):
                if q_name.lower() not in ("who", "is", "was", "the", "are") and q_name.lower() in sent.lower():
                    m = re.search(r'(?:is|was)\s+([A-Z][a-zA-Z\u00C0-\u024F\s]+?)(?:\.|,|;|$)', sent)
                    if m and len(m.group(1).strip()) > 2 and m.group(1).strip().lower() not in ("a", "an", "the"):
                        return m.group(1).strip().rstrip('.')

    if q_lower.startswith("where ") or "where was" in q_lower or "where is" in q_lower or "where were" in q_lower:
        for title, sent in all_sents_with_titles:
            for pattern in [
                r'(?:born|died|buried|raised|from)\s+in\s+([A-Z][a-zA-Z\s,]+?)(?:\.|,|$)',
                r'(?:located|situated)\s+in\s+([A-Z][a-zA-Z\s,]+?)(?:\.|,|$)',
                r'(?:lives?|lived|resides?)\s+in\s+([A-Z][a-zA-Z\s,]+?)(?:\.|,|$)',
            ]:
                m = re.search(pattern, sent)
                if m: return m.group(1).strip().rstrip('.')

    if "which film" in q_lower or "which movie" in q_lower:
        film_candidates = []
        for p in top_paths[:5]:
            for n in p.get("nodes", []):
                title = graph.node_titles.get(n, str(n))
                if any(kw in title.lower() for kw in ["film", "movie"]):
                    film_candidates.append(title)
        if film_candidates:
            return film_candidates[0]

    if "came out first" in q_lower or "came out earlier" in q_lower or "released first" in q_lower or "older" in q_lower or "born earlier" in q_lower or "born first" in q_lower:
        candidates = []
        for title, sent in all_sents_with_titles:
            m = re.search(r'(\d{4})', sent)
            if m:
                candidates.append((int(m.group(1)), title))
        if candidates:
            candidates.sort(key=lambda x: x[0])
            return candidates[0][1]

    if "when" in q_lower:
        for title, sent in all_sents_with_titles:
            m = re.search(r'(\d{1,2}\s+(?:January|february|march|april|may|june|july|august|september|october|november|december)\s+\d{4})', sent, re.IGNORECASE)
            if m: return m.group(1)
            m = re.search(r'((?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2},?\s+\d{4})', sent, re.IGNORECASE)
            if m: return m.group(1)
            m = re.search(r'(\d{4})', sent)
            if m: return m.group(1)

    for title, sent in all_sents_with_titles:
        for q_word in ["award", "nationality", "country", "occupation", "genre", "language", "capital", "religion", "cause"]:
            if q_word in q_lower and q_word in sent.lower():
                m = re.search(r'(?:is|was|are|were)\s+([A-Z][a-zA-Z\u00C0-\u024F\s]+?)(?:\.|,|$)', sent)
                if m and len(m.group(1).strip()) > 2:
                    return m.group(1).strip().rstrip('.')

    if q_lower.startswith("what") or q_lower.startswith("which"):
        for title, sent in all_sents_with_titles:
            for q_name in re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b', question):
                if q_name.lower() not in ("what", "which", "is", "was", "the", "are", "were", "did", "does") and q_name.lower() in sent.lower():
                    m = re.search(r'(?:is|was|are|were)\s+(?:a\s+|an\s+|the\s+)?([A-Z][a-zA-Z\u00C0-\u024F\s]+?)(?:\.|,|;|$)', sent)
                    if m and len(m.group(1).strip()) > 2:
                        return m.group(1).strip().rstrip('.')

    return ""


def _mmr_select_paths(paths: list, lambda_param: float = 0.5, top_k: int = 10) -> list:
    if not paths:
        return []

    scored = [(i, p, p.get("score", 0.0)) for i, p in enumerate(paths)]
    scored.sort(key=lambda x: x[2], reverse=True)

    selected = [scored[0][1]]
    selected_node_sets = [set(scored[0][1].get("nodes", []))]
    remaining = scored[1:]

    while len(selected) < top_k and remaining:
        best_idx = -1
        best_mmr = float('-inf')

        for j, (orig_idx, path, score) in enumerate(remaining):
            path_nodes = set(path.get("nodes", []))
            max_sim = 0.0
            for sel_nodes in selected_node_sets:
                if not path_nodes or not sel_nodes:
                    continue
                inter = len(path_nodes & sel_nodes)
                union = len(path_nodes | sel_nodes)
                sim = inter / union if union > 0 else 0.0
                max_sim = max(max_sim, sim)

            mmr = lambda_param * score - (1 - lambda_param) * max_sim
            if mmr > best_mmr:
                best_mmr = mmr
                best_idx = j

        if best_idx >= 0:
            _, best_path, _ = remaining.pop(best_idx)
            selected.append(best_path)
            selected_node_sets.append(set(best_path.get("nodes", [])))
        else:
            break

    return selected


def _build_context_with_all_docs(s: dict) -> tuple:
    context_parts = []
    valid_sp_map = {}
    title_to_sents = {}
    for ctx in s.get("context", []):
        title, sentences = ctx[0], ctx[1]
        title_to_sents[title] = sentences
        for idx, sent in enumerate(sentences):
            sent_id = f"[{title}::{idx}]"
            context_parts.append(f"{sent_id} {sent}")
            valid_sp_map[sent_id] = (title, idx)
    return "\n".join(context_parts), valid_sp_map, title_to_sents


def _build_context_from_paths(top_paths: list, graph, s: dict) -> tuple:
    context_parts = []
    valid_sp_map = {}
    title_to_sents = {}
    for ctx in s.get("context", []):
        title, sentences = ctx[0], ctx[1]
        title_to_sents[title] = sentences

    retrieved_titles = set()
    for p in top_paths:
        for n in p.get("nodes", []):
            title = graph.node_titles.get(n, str(n))
            retrieved_titles.add(title)

    for ctx in s.get("context", []):
        title, sentences = ctx[0], ctx[1]
        if title in retrieved_titles:
            for idx, sent in enumerate(sentences):
                sent_id = f"[{title}::{idx}]"
                context_parts.append(f"{sent_id} {sent}")
                valid_sp_map[sent_id] = (title, idx)

    return "\n".join(context_parts), valid_sp_map, title_to_sents


def run_inference():
    random.seed(42)

    MODEL_PATH = os.path.join(root_dir, "artifacts", "path_gat.pt")
    SQLITE_PATH = os.path.join(root_dir, "artifacts", "para.sqlite3")
    QA_JSON = os.path.join(root_dir, "data", "dev.json")
    PARA_JSONL = os.path.join(root_dir, "para_with_hyperlink.jsonl")

    ckpt = torch.load(MODEL_PATH, map_location=device)
    model = PathScorer(ckpt["cfg"]["emb_dim"], ckpt["cfg"]["hidden_dim"], ckpt["cfg"]["heads"], 0).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    conn = sqlite3.connect(SQLITE_PATH)
    with open(QA_JSON, "r", encoding="utf-8") as f:
        samples = json.load(f)

    test_samples = samples[:100]
    results = {"answer": {}, "sp": {}, "evidence": {}}

    ollama_cfg = OllamaConfig(model="qwen3:8b", temperature=0.3)

    _load_precomputed_embs()

    for i, s in enumerate(test_samples):
        qid, q_text = s["_id"], s["question"]
        try:
            graph = build_graph_for_sample(s, PARA_JSONL, conn, random.Random(42), max_nodes=128, skip_knn=True)
            node_titles = [graph.node_titles.get(n, n) for n in graph.nodes]

            x = _get_emb_batch(node_titles)
            q_emb = _get_emb_for_text(q_text)
            rel_list = list(set([str(e.get("rel", "hyperlink")) for e in graph.edges] + ["self_loop"]))
            rel_map = {r: v for r, v in zip(rel_list, _get_emb_batch(rel_list))}

            edges, e_attrs, e_types = [], [], []
            id2l = {n: idx for idx, n in enumerate(graph.nodes)}
            for e in graph.edges:
                if e["src"] in id2l and e["dst"] in id2l:
                    u, v = id2l[e["src"]], id2l[e["dst"]]
                    rel_str = str(e.get("rel", "hyperlink")).strip()
                    etype = EDGE_TYPE_MAP.get(rel_str, 0)
                    edges.extend([[u, v], [v, u]])
                    e_attrs.extend([rel_map.get(rel_str, rel_map.get("hyperlink"))] * 2)
                    e_types.extend([etype, etype])
            for j in range(len(graph.nodes)):
                edges.append([j, j])
                e_attrs.append(rel_map["self_loop"])
                e_types.append(EDGE_TYPE_MAP["self_loop"])

            top_paths = []
            node_imp_logits = None
            if graph.paths and edges:
                p_nodes = [[id2l[n] for n in p["nodes"] if n in id2l] for p in graph.paths if
                           [id2l[n] for n in p["nodes"] if n in id2l]]
                if p_nodes:
                    max_p = max(len(p) for p in p_nodes)
                    p_tensor = torch.zeros((len(p_nodes), max_p), dtype=torch.long, device=device)
                    p_mask = torch.zeros((len(p_nodes), max_p), device=device)
                    for j, p in enumerate(p_nodes):
                        p_tensor[j, :len(p)] = torch.tensor(p)
                        p_mask[j, :len(p)] = 1.0

                    edge_type_tensor = torch.tensor(e_types, dtype=torch.long, device=device)
                    with torch.no_grad():
                        path_logits, node_imp_logits = model(x, torch.tensor(edges, device=device).t(), torch.stack(e_attrs),
                                       p_tensor, p_mask, q_emb.expand(len(p_nodes), -1), q_emb.expand(len(graph.nodes), -1),
                                       edge_type_tensor)
                        scores = torch.sigmoid(path_logits).tolist()

                    for j, score in enumerate(scores):
                        graph.paths[j]["score"] = score
                    graph.paths.sort(key=lambda p_obj: p_obj.get("score", 0), reverse=True)

                    top_paths = _mmr_select_paths(graph.paths, lambda_param=0.5, top_k=10)

            path_context, valid_sp_map, title_to_sents = _build_context_from_paths(top_paths, graph, s)
            full_context, _, _ = _build_context_with_all_docs(s)

            if len(path_context) < 200 or "No valid path" in path_context or not top_paths:
                context = full_context
            elif len(path_context) < 800:
                context = path_context + "\n\n--- Additional Context ---\n" + full_context[:2000]
            else:
                context = path_context

            is_bool_q = _is_boolean_question(q_text)

            system_msg = (
                "You are a precise multi-hop QA system. You MUST answer in English. Output valid JSON only.\n"
                "CRITICAL RULES:\n"
                "1. If the question asks 'who/where/when/which/what', the answer MUST be a specific entity name, date, or place. NEVER answer 'no' or 'yes' to these questions.\n"
                "2. Only answer 'yes' or 'no' if the question is a yes/no question (starts with is/are/was/were/do/does/did).\n"
                "3. The answer must be EXACT - a single entity name, a date, 'yes', or 'no'. No explanations.\n"
                "4. Extract the answer directly from the documents. Do not guess."
            )

            if is_bool_q:
                prompt = (
                    f"Answer this yes/no question based on the documents.\n\n"
                    f"Documents:\n{context}\n\n"
                    f"Question: {q_text}\n\n"
                    f'Step 1: Find the relevant facts.\nStep 2: Determine if the answer is yes or no.\n\n'
                    f'Output JSON:\n{{\"answer\": \"yes or no\", \"evidence_ids\": [\"[Title::sent_idx]\"], \"evidence_triples\": [[\"Title\", \"relation\", \"Entity\"]]}}\n'
                )
            else:
                prompt = (
                    f"Answer this question based on the documents. The answer MUST be a specific entity name, date, or place.\n"
                    f"Do NOT answer 'no' or 'yes' - this is NOT a yes/no question.\n\n"
                    f"Documents:\n{context}\n\n"
                    f"Question: {q_text}\n\n"
                    f'Step 1: Identify key entities and relations from the question.\n'
                    f'Step 2: Find relevant facts from the documents.\n'
                    f'Step 3: Chain the facts to find the answer entity.\n\n'
                    f'Output JSON:\n{{\"answer\": \"EXACT entity name or date\", \"evidence_ids\": [\"[Title::sent_idx]\"], \"evidence_triples\": [[\"Title\", \"relation\", \"Entity\"]]}}\n'
                )

            all_responses = []
            for vote_idx in range(3):
                resp = ollama_chat_json(
                    [{"role": "system", "content": system_msg}, {"role": "user", "content": prompt}],
                    cfg=ollama_cfg,
                    timeout_s=120,
                    max_retries=2
                )
                all_responses.append(resp)
                time.sleep(0.5)

            best_resp = _smart_vote(all_responses, q_text)
            best_ans = best_resp.get("answer", "Unknown").strip()

            if not is_bool_q and best_ans.lower() in ("yes", "no"):
                for r in all_responses:
                    ans = r.get("answer", "").strip()
                    if ans.lower() not in ("yes", "no", "unknown", "error", "parse error", "no json", ""):
                        best_ans = ans
                        best_resp = r
                        break

            if not is_bool_q and best_ans.lower() in ("yes", "no"):
                fallback_ans = _extract_answer_from_context(q_text, context, title_to_sents, top_paths, graph, s.get("context", []))
                if fallback_ans:
                    best_ans = fallback_ans

            if re.search(r'[\u4e00-\u9fff]', str(best_ans)):
                retry_prompt = (
                    f"ANSWER IN ENGLISH ONLY. No Chinese.\n"
                    f"Question: {q_text}\n"
                    f"Documents:\n{context}\n"
                    f'JSON: {{"answer": "ENGLISH entity name", "evidence_ids": ["[Title::0]"], "evidence_triples": [["Title", "relation", "Entity"]]}}\n'
                )
                retry_resp = ollama_chat_json(
                    [{"role": "system", "content": "You MUST answer in English only. No Chinese ever."},
                     {"role": "user", "content": retry_prompt}],
                    cfg=ollama_cfg,
                    timeout_s=120,
                    max_retries=2
                )
                time.sleep(0.5)
                retry_ans = retry_resp.get("answer", "Unknown").strip()
                if not re.search(r'[\u4e00-\u9fff]', str(retry_ans)):
                    best_ans = retry_ans
                    best_resp = retry_resp

            if len(best_ans) > 80 and best_ans not in ("Unknown", "Error"):
                parts = best_ans.split('.')[0].split(',')[0].strip()
                if len(parts) > 3:
                    best_ans = parts

            _bad_ans_patterns = ("unknown", "no json", "parse error", "error", "no evidence", "",
                                 "no information", "no info", "not available", "not found", "none", "n/a")
            if best_ans.lower().strip() in _bad_ans_patterns or best_ans.lower().startswith("no information") or best_ans.lower().startswith("no evidence") or best_ans.lower().startswith("no info"):
                fallback_ans = _extract_answer_from_context(q_text, context, title_to_sents, top_paths, graph, s.get("context", []))
                if fallback_ans:
                    best_ans = fallback_ans

            results["answer"][qid] = best_ans

            sp_results = set()
            evidence_ids = best_resp.get("evidence_ids", [])
            if isinstance(evidence_ids, list):
                for eid in evidence_ids:
                    clean_eid = str(eid).strip(' "\'')
                    if clean_eid in valid_sp_map:
                        sp_results.add(valid_sp_map[clean_eid])
                    else:
                        m = re.match(r'\[(.+)::(\d+)\]', clean_eid)
                        if m:
                            t, idx = m.group(1), int(m.group(2))
                            for valid_key, sp_val in valid_sp_map.items():
                                if t in valid_key or valid_key.startswith(f"[{t}"):
                                    sp_results.add(sp_val)
                                    break

            if not sp_results and top_paths:
                node_imp_scores = torch.sigmoid(node_imp_logits).cpu().tolist() if node_imp_logits is not None else []
                for p in top_paths[:5]:
                    for n in p.get("nodes", []):
                        title = graph.node_titles.get(n, str(n))
                        if title in title_to_sents:
                            sents = title_to_sents[title]
                            n_idx = id2l.get(n, -1)
                            imp_score = node_imp_scores[n_idx] if 0 <= n_idx < len(node_imp_scores) else 0.5
                            max_sents = max(1, min(len(sents), int(3 * imp_score + 0.5)))
                            for sent_idx in range(max_sents):
                                sp_results.add((title, sent_idx))

            if not sp_results:
                for ctx in s.get("context", []):
                    title, sentences = ctx[0], ctx[1]
                    for idx, sent in enumerate(sentences):
                        best_ans_norm = normalize_answer(best_ans)
                        if best_ans_norm and best_ans_norm in normalize_answer(sent):
                            sp_results.add((title, idx))
                            break
                    if sp_results:
                        break

            results["sp"][qid] = [list(item) for item in sp_results]

            evidence_results = []
            evidence_triples = best_resp.get("evidence_triples", [])
            if isinstance(evidence_triples, list) and len(evidence_triples) > 0:
                for triple in evidence_triples:
                    if isinstance(triple, list) and len(triple) >= 3:
                        evidence_results.append([str(triple[0]), str(triple[1]), str(triple[2])])

            if not evidence_results:
                for title, sent_idx in list(sp_results)[:5]:
                    if title in title_to_sents and sent_idx < len(title_to_sents[title]):
                        best_edge = None
                        best_anchor = ""
                        for e in graph.edges:
                            if e.get("src") == title:
                                anchor = e.get("anchor", "")
                                dst = e.get("dst", "")
                                if anchor and dst and (best_anchor == "" or len(anchor) > len(best_anchor)):
                                    best_edge = e
                                    best_anchor = anchor
                        if best_edge:
                            rel = _infer_relation_from_anchor(best_anchor, title, best_edge["dst"], q_text)
                            evidence_results.append([title, rel, best_edge["dst"]])
                        else:
                            for e in graph.edges:
                                if e.get("src") == title:
                                    rel = e.get("rel", "related_to")
                                    evidence_results.append([title, rel, e.get("dst", title)])
                                    break

            if not evidence_results and sp_results:
                for title, sent_idx in list(sp_results)[:2]:
                    evidence_results.append([title, "related_to", title])

            results["evidence"][qid] = evidence_results

            print(f"[{i + 1}/{len(test_samples)}] Q: {q_text[:35]}...")
            print(f"   => Answer: {best_ans} | SP: {len(sp_results)} | Evidence: {len(evidence_results)}")

        except Exception as e:
            import traceback
            err_msg = f"Error at {qid}: {e}\n{traceback.format_exc()}"
            print(err_msg)
            with open(os.path.join(root_dir, "artifacts", "_inference_errors.log"), "a", encoding="utf-8") as ef:
                ef.write(err_msg + "\n")
            results["answer"][qid] = "Error"
            results["sp"][qid] = []
            results["evidence"][qid] = []

    pred_path = os.path.join(root_dir, "artifacts", "predictions.json")
    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Predictions saved to {pred_path}")

    evaluate_in_memory(results, test_samples)


if __name__ == "__main__":
    import sys
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

    _log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipeline_output.log")
    _log_file = open(_log_path, "a", encoding="utf-8", errors="replace")
    _orig_stdout = sys.stdout
    _orig_stderr = sys.stderr

    class TeeWriter:
        def __init__(self, stream, log):
            self.stream = stream
            self.log = log
        def write(self, data):
            try:
                self.stream.write(data)
            except OSError:
                pass
            self.log.write(data)
            self.log.flush()
        def flush(self):
            try:
                self.stream.flush()
            except OSError:
                pass
            self.log.flush()
        def isatty(self):
            try:
                return self.stream.isatty()
            except Exception:
                return False
        def fileno(self):
            try:
                return self.stream.fileno()
            except Exception:
                return -1
        @property
        def encoding(self):
            return getattr(self.stream, 'encoding', 'utf-8')

    sys.stdout = TeeWriter(_orig_stdout, _log_file)
    sys.stderr = TeeWriter(_orig_stderr, _log_file)

    try:
        run_inference()
    finally:
        sys.stdout = _orig_stdout
        sys.stderr = _orig_stderr
        _log_file.close()
