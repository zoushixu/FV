from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from hashlib import md5
from pathlib import Path
from typing import Any

from methods.llm import call_deepseek


TITLE_CANDIDATE_LIMIT = 50
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "were",
    "with",
}


def run_rag_method(samples: list[dict], api_config: dict, rag_config: dict) -> list[dict]:
    store = load_chroma_collection(rag_config["knowledge_path"], samples, rag_config)
    top_k = int(rag_config.get("top_k", 3))
    show_logs = bool(rag_config.get("show_logs", True))

    predictions = []
    for index, sample in enumerate(samples, start=1):
        query_start = time.perf_counter()
        retrieved = retrieve_evidence(sample["claim"], store, top_k=top_k)
        query_elapsed = time.perf_counter() - query_start

        llm_start = time.perf_counter()
        prompt = build_rag_prompt(sample["claim"], retrieved)
        result = call_deepseek(prompt, api_config)
        llm_elapsed = time.perf_counter() - llm_start

        elapsed_time = query_elapsed + llm_elapsed
        if show_logs:
            print(
                f"[RAG] {index}/{len(samples)} 检索 {query_elapsed:.2f} 秒，"
                f"LLM {llm_elapsed:.2f} 秒，合计 {elapsed_time:.2f} 秒"
            )

        predictions.append(
            {
                "id": sample["id"],
                "claim": sample["claim"],
                "gold_label": sample["gold_label"],
                "pred_label": result["label"],
                "method": "rag",
                "reason": result["reason"],
                "retrieved_evidence": [
                    format_evidence_text(item["title"], item["sentence_id"], item["text"])
                    for item in retrieved
                ],
                "elapsed_time": elapsed_time,
                "retrieval_time": query_elapsed,
                "llm_time": llm_elapsed,
                "raw_output": result["raw_output"],
            }
        )
    return predictions


def load_chroma_collection(knowledge_path: str, samples: list[dict], rag_config: dict) -> dict[str, Any]:
    wiki_dir = Path(knowledge_path)
    if not wiki_dir.exists() or not wiki_dir.is_dir():
        raise FileNotFoundError(f"RAG 需要一个存在的 wiki 目录：{wiki_dir}")

    index_dir = Path(rag_config["chroma_path"])
    index_dir.mkdir(parents=True, exist_ok=True)

    full_corpus = bool(rag_config.get("full_corpus", False))
    rebuild = bool(rag_config.get("rebuild_collection", False))
    show_logs = bool(rag_config.get("show_logs", True))
    collection_name = build_collection_name(samples, rag_config, full_corpus=full_corpus)
    db_path = index_dir / f"{collection_name}.sqlite3"

    if show_logs:
        mode_name = "full_corpus" if full_corpus else "claim_scoped"
        print(f"[RAG] 模式：{mode_name}")
        print(f"[RAG] 索引文件：{db_path}")
        print(f"[RAG] rebuild_collection = {rebuild}")

    if rebuild and db_path.exists():
        db_path.unlink()
        if show_logs:
            print("[RAG] 已删除同名旧索引，准备重建")

    title_index = load_or_build_title_index(wiki_dir)
    title_lookup_index = load_or_build_title_lookup_index(wiki_dir, title_index)
    scoped_titles = collect_candidate_titles(samples, title_index, title_lookup_index) if not full_corpus else None

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    ensure_schema(conn)
    existing_count = get_page_count(conn)

    if existing_count == 0:
        build_start = time.perf_counter()
        if full_corpus:
            stats = populate_full_corpus_pages(conn, wiki_dir, rag_config)
        else:
            stats = populate_claim_scoped_pages(conn, wiki_dir, samples, rag_config, title_index, title_lookup_index)
        build_elapsed = time.perf_counter() - build_start
        if show_logs:
            print_build_stats(stats, build_elapsed, get_page_count(conn))
    elif show_logs:
        print(f"[RAG] 复用已有索引，当前页面条目数：{existing_count}")

    return {
        "connection": conn,
        "db_path": db_path,
        "wiki_dir": wiki_dir,
        "title_index": title_index,
        "title_lookup_index": title_lookup_index,
        "scoped_titles": set(scoped_titles) if scoped_titles is not None else None,
        "page_top_k": int(rag_config.get("page_top_k", 5)),
        "sentence_top_k_per_page": int(rag_config.get("sentence_top_k_per_page", 2)),
        "max_sentences_per_page": int(rag_config.get("max_sentences_per_page", 8)),
    }


def ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS pages_fts USING fts5(
            doc_id UNINDEXED,
            normalized_title UNINDEXED,
            title,
            document,
            file UNINDEXED,
            line_number UNINDEXED
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS page_lookup (
            doc_id TEXT PRIMARY KEY,
            normalized_title TEXT NOT NULL,
            title TEXT NOT NULL,
            file TEXT NOT NULL,
            line_number INTEGER NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_page_lookup_title ON page_lookup(normalized_title)")
    conn.commit()


def get_page_count(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT COUNT(*) AS count FROM page_lookup").fetchone()
    return int(row["count"]) if row else 0


def populate_claim_scoped_pages(
    conn: sqlite3.Connection,
    wiki_dir: Path,
    samples: list[dict],
    rag_config: dict,
    title_index: dict[str, dict[str, Any]],
    title_lookup_index: dict[str, list[str]],
) -> dict[str, Any]:
    records, stats = build_sentence_records(wiki_dir, samples, rag_config, title_index, title_lookup_index)
    insert_records(conn, records, batch_size=int(rag_config.get("add_batch_size", 1000)))
    return stats


def build_sentence_records(
    wiki_dir: Path,
    samples: list[dict],
    rag_config: dict,
    title_index: dict[str, dict[str, Any]] | None = None,
    title_lookup_index: dict[str, list[str]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if title_index is None:
        title_index = load_or_build_title_index(wiki_dir)
    if title_lookup_index is None:
        title_lookup_index = load_or_build_title_lookup_index(wiki_dir, title_index)

    candidate_titles = collect_candidate_titles(samples, title_index, title_lookup_index)
    build_max_pages = rag_config.get("build_max_pages")
    build_fraction = rag_config.get("build_page_fraction")

    selected_titles = list(candidate_titles)
    if build_fraction is not None:
        fraction = float(build_fraction)
        if not 0 < fraction <= 1:
            raise ValueError("build_page_fraction 必须在 0 到 1 之间。")
        selected_count = max(1, math.ceil(len(selected_titles) * fraction))
        selected_titles = selected_titles[:selected_count]

    if build_max_pages is not None:
        selected_titles = selected_titles[: int(build_max_pages)]

    records: list[dict[str, Any]] = []
    for normalized_title in selected_titles:
        locator = title_index[normalized_title]
        item = load_page_item_by_locator(wiki_dir, locator["file"], int(locator["line_number"]))
        if item is None:
            continue
        records.append(build_page_record(item, locator["file"], int(locator["line_number"]), rag_config))

    return records, {
        "mode": "claim_scoped_pages",
        "candidate_title_count": len(candidate_titles),
        "candidate_page_count": len(candidate_titles),
        "selected_page_count": len(records),
        "record_count": len(records),
        "build_fraction": build_fraction,
        "build_max_pages": build_max_pages,
        "build_max_wiki_files": None,
    }


def populate_full_corpus_pages(conn: sqlite3.Connection, wiki_dir: Path, rag_config: dict) -> dict[str, Any]:
    build_max_wiki_files = rag_config.get("build_max_wiki_files")
    build_max_pages = rag_config.get("build_max_pages")
    batch_size = int(rag_config.get("add_batch_size", 1000))
    show_logs = bool(rag_config.get("show_logs", True))

    wiki_files = sorted(wiki_dir.glob("*.jsonl"))
    if build_max_wiki_files is not None:
        wiki_files = wiki_files[: int(build_max_wiki_files)]

    page_count = 0
    buffer: list[dict[str, Any]] = []
    file_count = 0

    for wiki_file in wiki_files:
        file_count += 1
        with wiki_file.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue

                item = json.loads(line)
                page_id = str(item.get("id", "")).strip()
                if not page_id:
                    continue

                page_count += 1
                if build_max_pages is not None and page_count > int(build_max_pages):
                    if buffer:
                        insert_records(conn, buffer, batch_size=batch_size)
                        buffer.clear()
                    return {
                        "mode": "full_corpus_pages",
                        "candidate_title_count": None,
                        "candidate_page_count": page_count - 1,
                        "selected_page_count": page_count - 1,
                        "record_count": page_count - 1,
                        "build_fraction": None,
                        "build_max_pages": build_max_pages,
                        "build_max_wiki_files": build_max_wiki_files,
                    }

                buffer.append(build_page_record(item, wiki_file.name, line_number, rag_config))
                if len(buffer) >= batch_size:
                    insert_records(conn, buffer, batch_size=batch_size)
                    buffer.clear()

        if show_logs and file_count % 10 == 0:
            print(f"[RAG] 全量建库进度：已处理 {file_count}/{len(wiki_files)} 个文件，累计页面 {page_count}")

    if buffer:
        insert_records(conn, buffer, batch_size=batch_size)

    return {
        "mode": "full_corpus_pages",
        "candidate_title_count": None,
        "candidate_page_count": page_count,
        "selected_page_count": page_count,
        "record_count": page_count,
        "build_fraction": None,
        "build_max_pages": build_max_pages,
        "build_max_wiki_files": build_max_wiki_files,
    }


def insert_records(conn: sqlite3.Connection, records: list[dict[str, Any]], batch_size: int = 1000) -> None:
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        conn.executemany(
            """
            INSERT OR REPLACE INTO page_lookup (doc_id, normalized_title, title, file, line_number)
            VALUES (:doc_id, :normalized_title, :title, :file, :line_number)
            """,
            [record["metadata"] for record in batch],
        )
        conn.executemany(
            """
            INSERT INTO pages_fts (doc_id, normalized_title, title, document, file, line_number)
            VALUES (:doc_id, :normalized_title, :title, :document, :file, :line_number)
            """,
            [
                {
                    "doc_id": record["metadata"]["doc_id"],
                    "normalized_title": record["metadata"]["normalized_title"],
                    "title": record["metadata"]["title"],
                    "document": record["document"],
                    "file": record["metadata"]["file"],
                    "line_number": record["metadata"]["line_number"],
                }
                for record in batch
            ],
        )
        conn.commit()


def build_page_record(item: dict, file_name: str, line_number: int, rag_config: dict) -> dict[str, Any]:
    page_id = str(item.get("id", "")).strip()
    page_title = display_title(page_id)
    normalized_title = normalize_title(page_id)
    intro_text = clean_wiki_markup(str(item.get("text", "")))
    sentence_preview = " ".join(
        sentence_text
        for _, sentence_text in extract_page_sentences(item, limit=int(rag_config.get("max_sentences_per_page", 8)))
    )
    document = " ".join(part for part in [page_title, intro_text, sentence_preview] if part).strip() or page_title

    return {
        "id": f"{page_id}::page::{file_name}::{line_number}",
        "document": document,
        "metadata": {
            "doc_id": page_id,
            "title": page_title,
            "normalized_title": normalized_title,
            "file": file_name,
            "line_number": line_number,
        },
    }


def retrieve_evidence(claim: str, store: dict[str, Any], top_k: int = 3) -> list[dict]:
    page_top_k = max(store["page_top_k"], top_k)
    page_candidates = search_pages(claim, store, limit=page_top_k)

    sentence_candidates = []
    for page in page_candidates:
        item = load_page_item_by_locator(store["wiki_dir"], page["file"], page["line_number"])
        if item is None:
            continue

        sentences = extract_page_sentences(item, limit=store["max_sentences_per_page"])
        scored_sentences = []
        for sentence_id, sentence_text in sentences:
            sentence_score = score_evidence_match(claim, page["title"], sentence_text)
            scored_sentences.append(
                {
                    "doc_id": page["doc_id"],
                    "title": page["title"],
                    "sentence_id": sentence_id,
                    "text": sentence_text,
                    "bm25_score": page["bm25_score"],
                    "match_score": sentence_score,
                }
            )

        scored_sentences.sort(key=lambda item: (item["match_score"], item["bm25_score"]), reverse=True)
        sentence_candidates.extend(scored_sentences[: store["sentence_top_k_per_page"]])

    sentence_candidates.sort(key=lambda item: (item["match_score"], item["bm25_score"]), reverse=True)
    return sentence_candidates[:top_k]


def search_pages(claim: str, store: dict[str, Any], limit: int) -> list[dict[str, Any]]:
    conn = store["connection"]
    title_index = store["title_index"]
    title_lookup_index = store["title_lookup_index"]
    scoped_titles = store["scoped_titles"]

    exact_title_matches = collect_exact_title_matches(claim, title_index, title_lookup_index)
    exact_doc_ids = {
        title_index[title]["page_id"]
        for title in exact_title_matches
        if title in title_index and (scoped_titles is None or title in scoped_titles)
    }

    fts_query = build_fts_query(claim)
    rows: list[sqlite3.Row] = []
    if fts_query:
        rows = conn.execute(
            """
            SELECT doc_id, normalized_title, title, file, line_number, bm25(pages_fts) AS rank
            FROM pages_fts
            WHERE pages_fts MATCH ?
            ORDER BY rank
            LIMIT ?
            """,
            (fts_query, max(limit * 8, 20)),
        ).fetchall()

    page_candidates = []
    seen_doc_ids = set()
    for row in rows:
        normalized_title = str(row["normalized_title"])
        if scoped_titles is not None and normalized_title not in scoped_titles:
            continue
        page_candidates.append(
            {
                "doc_id": str(row["doc_id"]),
                "title": str(row["title"]),
                "file": str(row["file"]),
                "line_number": int(row["line_number"]),
                "bm25_score": -float(row["rank"]),
                "page_match_score": score_page_match(claim, str(row["title"])),
                "exact_bonus": 30 if str(row["doc_id"]) in exact_doc_ids else 0,
            }
        )
        seen_doc_ids.add(str(row["doc_id"]))

    missing_doc_ids = [doc_id for doc_id in exact_doc_ids if doc_id not in seen_doc_ids]
    if missing_doc_ids:
        placeholders = ",".join("?" for _ in missing_doc_ids)
        rows = conn.execute(
            f"""
            SELECT doc_id, normalized_title, title, file, line_number
            FROM page_lookup
            WHERE doc_id IN ({placeholders})
            """,
            missing_doc_ids,
        ).fetchall()
        for row in rows:
            page_candidates.append(
                {
                    "doc_id": str(row["doc_id"]),
                    "title": str(row["title"]),
                    "file": str(row["file"]),
                    "line_number": int(row["line_number"]),
                    "bm25_score": 0.0,
                    "page_match_score": score_page_match(claim, str(row["title"])),
                    "exact_bonus": 30,
                }
            )

    page_candidates.sort(
        key=lambda item: (item["exact_bonus"], item["page_match_score"], item["bm25_score"]),
        reverse=True,
    )
    return page_candidates[:limit]


def collect_exact_title_matches(
    claim: str,
    title_index: dict[str, dict[str, Any]],
    title_lookup_index: dict[str, list[str]],
) -> list[str]:
    matches: set[str] = set()
    candidates = [claim, *extract_entity_candidates(claim)]
    for candidate in candidates:
        normalized_title = normalize_title(candidate)
        if normalized_title in title_index:
            matches.add(normalized_title)

        lookup_key = normalize_lookup_text(candidate)
        for title in title_lookup_index.get(lookup_key, []):
            matches.add(title)

    return sorted(matches)


def build_fts_query(claim: str) -> str:
    tokens = [token for token in tokenize(claim) if len(token) > 1]
    if not tokens:
        return ""
    return " OR ".join(f'"{token}"' for token in tokens)


def load_page_item_by_locator(wiki_dir: Path, file_name: str, line_number: int) -> dict[str, Any] | None:
    file_path = wiki_dir / file_name
    if not file_path.exists():
        return None

    with file_path.open("r", encoding="utf-8") as handle:
        for current_line, raw_line in enumerate(handle, start=1):
            if current_line != line_number:
                continue
            line = raw_line.strip()
            if not line:
                return None
            return json.loads(line)
    return None


def build_rag_prompt(claim: str, evidence_list: list[dict]) -> str:
    if evidence_list:
        evidence_text = "\n".join(
            f"[{index + 1}] {format_evidence_text(item['title'], item['sentence_id'], item['text'])}"
            for index, item in enumerate(evidence_list)
        )
    else:
        evidence_text = "没有检索到相关证据。"

    return f"""
你是一个事实校验系统。请根据给定证据判断陈述属于以下哪一种标签：
1. correct：证据支持该陈述
2. incorrect：证据反驳该陈述
3. insufficient：证据不足，无法判断

要求：
1. 尽量只依据证据作答
2. 只输出 JSON
3. 输出格式必须是：
{{"label":"correct|incorrect|insufficient","reason":"一句简短中文理由"}}

陈述：{claim}

证据：
{evidence_text}
""".strip()


def load_or_build_title_index(wiki_dir: Path) -> dict[str, dict[str, Any]]:
    index_path = wiki_dir / "_title_index.json"
    if index_path.exists():
        return json.loads(index_path.read_text(encoding="utf-8"))

    title_index: dict[str, dict[str, Any]] = {}
    for wiki_file in sorted(wiki_dir.glob("*.jsonl")):
        with wiki_file.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                item = json.loads(line)
                page_id = str(item.get("id", "")).strip()
                if not page_id:
                    continue

                normalized_title = normalize_title(page_id)
                title_index[normalized_title] = {
                    "page_id": page_id,
                    "file": wiki_file.name,
                    "line_number": line_number,
                }

    index_path.write_text(json.dumps(title_index, ensure_ascii=False), encoding="utf-8")
    return title_index


def load_or_build_title_lookup_index(
    wiki_dir: Path,
    title_index: dict[str, dict[str, Any]],
) -> dict[str, list[str]]:
    lookup_path = wiki_dir / "_title_lookup_index.json"
    if lookup_path.exists():
        return json.loads(lookup_path.read_text(encoding="utf-8"))

    lookup_index: dict[str, list[str]] = {}
    for normalized_title in title_index:
        lookup_key = normalize_lookup_text(normalized_title)
        if not lookup_key:
            continue
        lookup_index.setdefault(lookup_key, []).append(normalized_title)

    lookup_path.write_text(json.dumps(lookup_index, ensure_ascii=False), encoding="utf-8")
    return lookup_index


def collect_candidate_titles(
    samples: list[dict],
    title_index: dict[str, dict[str, Any]],
    title_lookup_index: dict[str, list[str]],
) -> list[str]:
    candidate_titles: set[str] = set()

    for sample in samples:
        candidate_titles.update(collect_exact_title_matches(sample["claim"], title_index, title_lookup_index))

    if candidate_titles:
        return sorted(candidate_titles)

    searchable_titles = {title: set(tokenize(title)) for title in title_index}
    for sample in samples:
        claim_tokens = set(tokenize(sample["claim"]))
        scored_titles = []
        for title, title_tokens in searchable_titles.items():
            overlap = len(claim_tokens & title_tokens)
            if overlap > 0:
                scored_titles.append((overlap, title))
        scored_titles.sort(key=lambda item: item[0], reverse=True)
        for _, title in scored_titles[:TITLE_CANDIDATE_LIMIT]:
            candidate_titles.add(title)

    return sorted(candidate_titles)


def build_collection_name(samples: list[dict], rag_config: dict, full_corpus: bool = False) -> str:
    prefix = str(rag_config.get("collection_prefix", "fever_pages")).strip() or "fever_pages"
    if full_corpus:
        max_sentences = int(rag_config.get("max_sentences_per_page", 8))
        max_wiki_files = rag_config.get("build_max_wiki_files")
        max_pages = rag_config.get("build_max_pages")
        return f"{prefix}_full_pages_s{max_sentences}_f{max_wiki_files}_p{max_pages}"

    signature = build_claim_signature(samples)
    return f"{prefix}_{signature}"


def extract_entity_candidates(claim: str) -> list[str]:
    matches = re.findall(r"[A-Z][A-Za-z0-9'._-]*(?:\s+[A-Z][A-Za-z0-9'._-]*)*", claim)
    cleaned = []
    for match in matches:
        value = match.strip(" .,;:!?\"'")
        if len(value) >= 2:
            cleaned.append(value)
    return cleaned


def extract_page_sentences(item: dict, limit: int = 8) -> list[tuple[int, str]]:
    lines_field = str(item.get("lines", ""))
    sentences = []
    for raw_line in lines_field.splitlines():
        parts = raw_line.split("\t", 1)
        if len(parts) != 2 or not parts[0].isdigit():
            continue

        sentence_id = int(parts[0])
        sentence_text = clean_wiki_markup(parts[1].strip())
        if sentence_text:
            sentences.append((sentence_id, sentence_text))
        if len(sentences) >= limit:
            break

    if not sentences:
        intro = clean_wiki_markup(str(item.get("text", "")))
        if intro:
            sentences.append((0, intro))

    return sentences


def clean_wiki_markup(text: str) -> str:
    cleaned = text.replace("-LRB-", "(").replace("-RRB-", ")")
    cleaned = cleaned.replace("-LSB-", "[").replace("-RSB-", "]")
    cleaned = cleaned.replace("-LCB-", "{").replace("-RCB-", "}")
    cleaned = cleaned.replace("_", " ")
    return " ".join(cleaned.split())


def normalize_title(title: str) -> str:
    return clean_wiki_markup(title).lower()


def normalize_lookup_text(text: str) -> str:
    cleaned = clean_wiki_markup(text)
    cleaned = re.sub(r"[^A-Za-z0-9\s]", " ", cleaned.lower())
    return " ".join(cleaned.split())


def display_title(title: str) -> str:
    return clean_wiki_markup(title)


def format_evidence_text(title: str, sentence_id: int, text: str) -> str:
    return f"{title} [sentence {sentence_id}]: {text}"


def build_claim_signature(samples: list[dict]) -> str:
    joined_claims = "\n".join(sample["claim"] for sample in samples)
    return md5(joined_claims.encode("utf-8")).hexdigest()[:12]


def score_page_match(claim: str, title: str) -> int:
    claim_tokens = set(tokenize(claim))
    title_tokens = set(tokenize(title))
    score = 3 * len(claim_tokens & title_tokens)

    normalized_title = normalize_title(title)
    for entity in extract_entity_candidates(claim):
        normalized_entity = normalize_title(entity)
        if normalized_entity == normalized_title:
            score += 12
        elif normalized_entity and (
            normalized_entity in normalized_title or normalized_title in normalized_entity
        ):
            score += 4
    return score


def score_evidence_match(claim: str, title: str, text: str) -> int:
    claim_tokens = set(tokenize(claim))
    title_tokens = set(tokenize(title))
    text_tokens = set(tokenize(text))

    score = 0
    score += 3 * len(claim_tokens & title_tokens)
    score += 2 * len(claim_tokens & text_tokens)

    normalized_title = normalize_title(title)
    for entity in extract_entity_candidates(claim):
        normalized_entity = normalize_title(entity)
        if normalized_entity == normalized_title:
            score += 12
        elif normalized_entity and (
            normalized_entity in normalized_title or normalized_title in normalized_entity
        ):
            score += 4
    return score


def print_build_stats(stats: dict[str, Any], build_elapsed: float, collection_count: int) -> None:
    print(f"[RAG] 建库模式：{stats['mode']}")
    if stats["candidate_title_count"] is not None:
        print(f"[RAG] 候选标题数：{stats['candidate_title_count']}")
    print(f"[RAG] 候选页面数：{stats['candidate_page_count']}")
    print(f"[RAG] 实际建库页面数：{stats['selected_page_count']}")
    print(f"[RAG] 实际建库条目数：{stats['record_count']}")
    if stats["build_fraction"] is not None:
        print(f"[RAG] 当前采用页面比例：{stats['build_fraction']:.2%}")
    if stats["build_max_wiki_files"] is not None:
        print(f"[RAG] 当前文件上限：{stats['build_max_wiki_files']}")
    if stats["build_max_pages"] is not None:
        print(f"[RAG] 当前页面上限：{stats['build_max_pages']}")
    print(f"[RAG] 建库耗时：{build_elapsed:.2f} 秒")
    print(f"[RAG] 建库完成后页面条目数：{collection_count}")


def tokenize(text: str) -> list[str]:
    cleaned = clean_wiki_markup(text)
    cleaned = re.sub(r"[^A-Za-z0-9\s]", " ", cleaned.lower())
    return [token for token in cleaned.split() if token and token not in STOPWORDS]