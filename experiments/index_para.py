import argparse
import json
import os
import sqlite3
import sys
import time
from typing import Optional


def _norm_title(title: str) -> str:
    t = title.strip().lower()
    t = t.replace("_", " ")
    t = " ".join(t.split())
    return t


def build_index(
    para_jsonl_path: str,
    sqlite_path: str,
    *,
    progress_every: int = 200_000,
    max_lines: Optional[int] = None,
) -> None:
    if os.path.exists(sqlite_path):
        os.remove(sqlite_path)

    out_dir = os.path.dirname(os.path.abspath(sqlite_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    conn = sqlite3.connect(sqlite_path)
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL;")
    cur.execute("PRAGMA synchronous=OFF;")
    cur.execute(
        """
        CREATE TABLE para_offset (
            byte_offset INTEGER PRIMARY KEY,
            wiki_id TEXT NOT NULL,
            title TEXT NOT NULL,
            title_norm TEXT NOT NULL
        );
        """
    )
    cur.execute("CREATE INDEX idx_para_title_norm ON para_offset(title_norm);")
    cur.execute("CREATE INDEX idx_para_wiki_id ON para_offset(wiki_id);")
    conn.commit()

    t0 = time.time()
    n = 0
    with open(para_jsonl_path, "rb") as f:
        while True:
            off = f.tell()
            line = f.readline()
            if not line:
                break
            try:
                s = line.decode("utf-8", errors="strict").strip()
            except UnicodeDecodeError:
                continue
            if not s:
                continue

            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue

            wiki_id = str(obj.get("id", "")).strip()
            title = str(obj.get("title", "")).strip()
            if not wiki_id or not title:
                continue

            cur.execute(
                "INSERT INTO para_offset(byte_offset, wiki_id, title, title_norm) VALUES(?,?,?,?)",
                (off, wiki_id, title, _norm_title(title)),
            )

            n += 1
            if progress_every and n % progress_every == 0:
                dt = time.time() - t0
                print(f"indexed {n} lines, {dt:.1f}s", file=sys.stderr)
                conn.commit()

            if max_lines is not None and n >= max_lines:
                break

    conn.commit()
    conn.close()
    dt = time.time() - t0
    print(f"done. indexed={n}, sqlite={sqlite_path}, elapsed={dt:.1f}s")


def main(argv: Optional[list[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Index para_with_hyperlink.jsonl into sqlite (byte offsets).")
    p.add_argument("--para_jsonl", type=str, required=True)
    p.add_argument("--sqlite_out", type=str, default="para_with_hyperlink.index.sqlite3")
    p.add_argument("--progress_every", type=int, default=200_000)
    p.add_argument(
        "--max_lines",
        type=int,
        default=None,
        help="Stop after indexing N lines (debug only). Omit for full index.",
    )
    args = p.parse_args(argv)

    build_index(
        args.para_jsonl,
        args.sqlite_out,
        progress_every=args.progress_every,
        max_lines=args.max_lines,
    )


if __name__ == "__main__":
    main()