from __future__ import annotations

import time
from typing import Any

from methods.llm import call_deepseek
from methods.rag import (
    build_rag_prompt,
    load_chroma_collection,
    retrieve_evidence,
    format_evidence_text,
)
from methods.evidence_reranker import EvidenceSelector


def run_rag_with_selector_method(samples: list[dict], api_config: dict, rag_config: dict) -> list[dict]:
    """
    RAG方法 + 自动证据选择器
    
    Args:
        samples: 样本列表
        api_config: API配置
        rag_config: RAG配置
    
    Returns:
        预测结果列表
    """
    store = load_chroma_collection(rag_config["knowledge_path"], samples, rag_config)
    top_k = int(rag_config.get("top_k", 7))
    show_logs = bool(rag_config.get("show_logs", True))
    
    # 初始化自动证据选择器（使用BM25方法）
    evidence_selector = EvidenceSelector(method="bm25")

    predictions = []
    for index, sample in enumerate(samples, start=1):
        query_start = time.perf_counter()
        
        # 先获取更多候选证据
        retrieved = retrieve_evidence(sample["claim"], store, top_k=top_k * 2)
        
        # 使用自动证据选择器进行重排序
        if retrieved:
            candidates = [
                {
                    "text": item["text"],
                    "title": item["title"],
                    "sentence_id": item["sentence_id"],
                    "doc_id": item["doc_id"],
                }
                for item in retrieved
            ]
            selected = evidence_selector.select(sample["claim"], candidates, top_k=top_k)
            # 转换回原来的格式
            retrieved = [
                {
                    "title": item["title"],
                    "sentence_id": item["sentence_id"],
                    "text": item["text"],
                    "doc_id": item["doc_id"],
                }
                for item in selected
            ]
        
        query_elapsed = time.perf_counter() - query_start

        llm_start = time.perf_counter()
        prompt = build_rag_prompt(sample["claim"], retrieved)
        result = call_deepseek(prompt, api_config)
        llm_elapsed = time.perf_counter() - llm_start

        elapsed_time = query_elapsed + llm_elapsed
        if show_logs:
            print(
                f"[RAG+Selector] {index}/{len(samples)} 检索 {query_elapsed:.2f} 秒，"
                f"LLM {llm_elapsed:.2f} 秒，合计 {elapsed_time:.2f} 秒"
            )

        predictions.append(
            {
                "id": sample["id"],
                "claim": sample["claim"],
                "gold_label": sample["gold_label"],
                "pred_label": result["label"],
                "method": "rag_with_selector",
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