from __future__ import annotations

import time

from methods.llm import call_deepseek
from methods.rag import (
    build_rag_prompt,
    load_chroma_collection,
    retrieve_evidence,
)
from methods.evidence_reranker import EvidenceSelector


def run_rag_cot_with_selector_method(samples: list[dict], api_config: dict, rag_config: dict) -> list[dict]:
    """
    RAG+CoT方法 + 自动证据选择器
    
    Args:
        samples: 样本列表
        api_config: API配置
        rag_config: RAG配置
    
    Returns:
        预测结果列表
    """
    collection = load_chroma_collection(rag_config["knowledge_path"], samples, rag_config)
    top_k = int(rag_config.get("top_k", 7))
    
    # 初始化自动证据选择器（使用BM25方法）
    evidence_selector = EvidenceSelector(method="bm25")

    predictions = []
    for index, sample in enumerate(samples, start=1):
        start_time = time.perf_counter()
        
        # 先获取更多候选证据
        retrieved = retrieve_evidence(sample["claim"], collection, top_k=top_k * 2)
        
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
        
        prompt = build_rag_cot_with_selector_prompt(sample["claim"], retrieved)
        result = call_deepseek(prompt, api_config)
        elapsed_time = time.perf_counter() - start_time

        print(f"[RAG+CoT+Selector] {index}/{len(samples)} 用时 {elapsed_time:.2f} 秒")

        predictions.append(
            {
                "id": sample["id"],
                "claim": sample["claim"],
                "gold_label": sample["gold_label"],
                "pred_label": result["label"],
                "method": "rag_cot_with_selector",
                "reason": result["reason"],
                "retrieved_evidence": [
                    f"{item['title']} [sentence {item['sentence_id']}]: {item['text']}"
                    for item in retrieved
                ],
                "elapsed_time": elapsed_time,
                "raw_output": result["raw_output"],
            }
        )
    return predictions


def build_rag_cot_with_selector_prompt(claim: str, evidence_list: list[dict]) -> str:
    """
    构建RAG+CoT+证据选择器的提示词
    
    Args:
        claim: 待验证的陈述
        evidence_list: 证据列表
    
    Returns:
        格式化的提示词
    """
    base_prompt = build_rag_prompt(claim, evidence_list)
    return (
        base_prompt
        + "\n\n请先在心里按下面步骤思考，再输出最终JSON：\n"
        + "1. 分析每条证据的相关性和可靠性\n"
        + "2. 提取陈述中的核心事实\n"
        + "3. 逐条检查证据是否支持或反驳核心事实\n"
        + "4. 如果证据不足，则输出 insufficient\n"
        + "5. 最终不要展示推理过程，只输出JSON"
    )