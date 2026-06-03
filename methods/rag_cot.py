from __future__ import annotations

import time

from methods.llm import call_deepseek
from methods.rag import build_rag_prompt, load_chroma_collection, retrieve_evidence


def run_rag_cot_method(samples: list[dict], api_config: dict, rag_config: dict) -> list[dict]:
    collection = load_chroma_collection(rag_config["knowledge_path"], samples, rag_config)
    top_k = int(rag_config.get("top_k", 3))

    predictions = []
    for index, sample in enumerate(samples, start=1):
        start_time = time.perf_counter()
        retrieved = retrieve_evidence(sample["claim"], collection, top_k=top_k)
        prompt = build_rag_cot_prompt(sample["claim"], retrieved)
        result = call_deepseek(prompt, api_config)
        elapsed_time = time.perf_counter() - start_time

        print(f"[RAG+CoT] {index}/{len(samples)} 用时 {elapsed_time:.2f} 秒")

        predictions.append(
            {
                "id": sample["id"],
                "claim": sample["claim"],
                "gold_label": sample["gold_label"],
                "pred_label": result["label"],
                "method": "rag_cot",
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


def build_rag_cot_prompt(claim: str, evidence_list: list[dict]) -> str:
    base_prompt = build_rag_prompt(claim, evidence_list)
    return (
        base_prompt
        + "\n\n请先在心里按下面步骤思考，再输出最终 JSON：\n"
        + "1. 提取陈述中的核心事实\n"
        + "2. 逐条检查证据是否支持或反驳\n"
        + "3. 如果证据不足，则输出 insufficient\n"
        + "4. 最终不要展示推理过程，只输出 JSON"
    )