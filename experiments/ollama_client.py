import json
import urllib.error
import urllib.request
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class OllamaConfig:
    base_url: str = "http://127.0.0.1:11434"
    model: str = "qwen3:8b"
    temperature: float = 0.0


def ollama_chat_json(
        messages: List[Dict[str, str]],
        *,
        cfg: OllamaConfig,
        timeout_s: int = 150,
        max_retries: int = 3,
) -> Dict[str, Any]:
    url = cfg.base_url.rstrip("/") + "/api/chat"
    payload = {
        "model": cfg.model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": cfg.temperature},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    last_error = None
    for attempt in range(max_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")

            data = json.loads(raw)
            content = data["message"]["content"]

            content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL)
            content = content.strip()

            match = re.search(r'\{.*\}', content, re.DOTALL)
            if match:
                clean_json_str = match.group(0)
                try:
                    return json.loads(clean_json_str)
                except json.JSONDecodeError:
                    clean_json_str = re.sub(r',\s*}', '}', clean_json_str)
                    clean_json_str = re.sub(r',\s*]', ']', clean_json_str)
                    try:
                        return json.loads(clean_json_str)
                    except json.JSONDecodeError:
                        return {"answer": "Parse Error", "evidence_ids": [], "evidence_triples": []}
            else:
                return {"answer": "No JSON", "evidence_ids": [], "evidence_triples": []}
        except (urllib.error.URLError, TimeoutError, Exception) as e:
            last_error = e
            if attempt < max_retries:
                time.sleep(2)
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                continue

    return {"answer": "Error", "evidence_ids": [], "evidence_triples": []}


def classify_hyperlink_relation(
        *,
        src_title: str,
        sentence: str,
        anchor: str,
        ref_title: str,
        cfg: OllamaConfig,
) -> str:
    """
    让大模型根据上下文句子，推断维基百科超链接背后的具体语义关系。
    """
    system = (
        "You are an information extraction assistant. "
        "Return ONLY valid JSON with keys: relation (string), confidence (number 0-1). "
        "relation must be a short snake_case English predicate like: member_of, located_in, "
        "occupation, founded_by, part_of, instance_of, spouse, nationality, subsidiary_of."
    )
    user = (
        f"src_article_title: {src_title}\n"
        f"sentence: {sentence}\n"
        f"anchor_text: {anchor}\n"
        f"target_article_title: {ref_title}\n"
        "Task: infer the most likely semantic relation expressed by this hyperlink in context.\n"
    )

    out = ollama_chat_json(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        cfg=cfg,
    )
    rel = out.get("relation", "")
    if not isinstance(rel, str) or not rel.strip():
        raise ValueError(f"Bad Ollama JSON: {out}")

    return rel.strip()