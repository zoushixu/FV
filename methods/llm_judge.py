from __future__ import annotations

import time
from typing import Any, List

from methods.llm import call_deepseek
from methods.evidence_reranker import EvidenceSelector


def run_llm_judge_method(samples: List[dict], api_config: dict, rag_config: dict) -> List[dict]:
    """
    LLM-as-a-Judge 方法：使用大模型直接判断陈述是否与证据一致
    
    Args:
        samples: 样本列表
        api_config: API 配置
        rag_config: RAG 配置
    
    Returns:
        预测结果列表
    """
    from methods.rag import load_chroma_collection, retrieve_evidence
    
    store = load_chroma_collection(rag_config["knowledge_path"], samples, rag_config)
    top_k = int(rag_config.get("top_k", 7))
    show_logs = bool(rag_config.get("show_logs", True))
    enable_selector = bool(rag_config.get("enable_evidence_selector", True))
    
    # 初始化自动证据选择器（使用 BM25 避免网络问题）
    evidence_selector = EvidenceSelector(method="bm25") if enable_selector else None
    
    predictions = []
    for index, sample in enumerate(samples, start=1):
        query_start = time.perf_counter()
        
        if enable_selector:
            # 使用自动证据选择器：先获取更多候选
            retrieved = retrieve_evidence(sample["claim"], store, top_k=top_k * 2)
            
            # 使用自动证据选择器进行重排序
            if retrieved:
                candidates = [
                    {"text": item["text"], "title": item["title"], "sentence_id": item["sentence_id"], "doc_id": item["doc_id"]}
                    for item in retrieved
                ]
                selected = evidence_selector.select(sample["claim"], candidates, top_k=top_k)
                # 转换回原来的格式
                retrieved = [
                    {"title": item["title"], "sentence_id": item["sentence_id"], "text": item["text"], "doc_id": item["doc_id"]}
                    for item in selected
                ]
        else:
            # 不使用自动证据选择器：直接获取top_k
            retrieved = retrieve_evidence(sample["claim"], store, top_k=top_k)
        
        query_elapsed = time.perf_counter() - query_start
        
        llm_start = time.perf_counter()
        prompt = build_llm_judge_prompt(sample["claim"], retrieved)
        result = call_deepseek(prompt, api_config)
        llm_elapsed = time.perf_counter() - llm_start
        
        elapsed_time = query_elapsed + llm_elapsed
        
        if show_logs:
            print(
                f"[LLM-Judge] {index}/{len(samples)} 检索 {query_elapsed:.2f} 秒，"
                f"LLM {llm_elapsed:.2f} 秒，合计 {elapsed_time:.2f} 秒"
            )
        
        predictions.append({
            "id": sample["id"],
            "claim": sample["claim"],
            "gold_label": sample["gold_label"],
            "pred_label": result["label"],
            "method": "llm_judge",
            "reason": result["reason"],
            "retrieved_evidence": [
                f"{item['title']} [sentence {item['sentence_id']}]: {item['text']}"
                for item in retrieved
            ],
            "elapsed_time": elapsed_time,
            "retrieval_time": query_elapsed,
            "llm_time": llm_elapsed,
            "raw_output": result["raw_output"],
        })
    
    return predictions


def build_llm_judge_prompt(claim: str, evidence_list: List[dict]) -> str:
    """
    构建 LLM-as-a-Judge 的提示词
    
    核心问题：陈述是否与证据一致？
    
    Args:
        claim: 待验证的陈述
        evidence_list: 证据列表
    
    Returns:
        格式化的提示词
    """
    if evidence_list:
        evidence_text = "\n".join(
            f"[{index + 1}] {item['title']} [sentence {item['sentence_id']}]: {item['text']}"
            for index, item in enumerate(evidence_list)
        )
    else:
        evidence_text = "没有检索到相关证据。"
    
    return f"""
你是一个专业的事实判断法官。你的任务是根据提供的证据来判断陈述的真实性。

核心问题：陈述是否与证据一致？

判断规则：
1. 你必须严格依据提供的证据进行判断，不能使用外部知识
2. 如果证据明确支持陈述，选择 correct
3. 如果证据明确反驳陈述，选择 incorrect  
4. 如果证据不足以做出明确判断，选择 insufficient
5. 当证据存在矛盾时，选择 insufficient

请输出 JSON 格式的结果：
{{"label":"correct|incorrect|insufficient","reason":"一句简短中文理由"}}

陈述 (Claim): {claim}

证据 (Evidence):
{evidence_text}
""".strip()


def run_multi_hop_verification(samples: List[dict], api_config: dict, rag_config: dict) -> List[dict]:
    """
    多跳事实验证方法：适用于 HoVer 数据集
    
    Args:
        samples: 样本列表（包含多跳推理链）
        api_config: API 配置
        rag_config: RAG 配置
    
    Returns:
        预测结果列表
    """
    from methods.rag import load_chroma_collection, retrieve_evidence
    
    store = load_chroma_collection(rag_config["knowledge_path"], samples, rag_config)
    top_k = int(rag_config.get("top_k", 7))
    show_logs = bool(rag_config.get("show_logs", True))
    
    predictions = []
    for index, sample in enumerate(samples, start=1):
        claim = sample["claim"]
        
        query_start = time.perf_counter()
        
        # 自动生成推理链：从 claim 中提取实体作为推理步骤
        entities = extract_entities_for_multi_hop(claim)
        
        # 多跳检索：为每个实体检索证据
        all_evidence = []
        for entity in entities:
            retrieved = retrieve_evidence(entity, store, top_k=top_k)
            all_evidence.extend(retrieved)
        
        # 也为原始 claim 检索证据
        claim_evidence = retrieve_evidence(claim, store, top_k=top_k)
        all_evidence.extend(claim_evidence)
        
        # 去重
        seen = set()
        unique_evidence = []
        for ev in all_evidence:
            key = f"{ev['title']}_{ev['sentence_id']}"
            if key not in seen:
                seen.add(key)
                unique_evidence.append(ev)
        
        # 构建推理链（基于检索到的证据标题）
        chain = [f"查找关于 {entity} 的信息" for entity in entities]
        
        query_elapsed = time.perf_counter() - query_start
        
        llm_start = time.perf_counter()
        prompt = build_multi_hop_prompt(claim, chain, unique_evidence)
        result = call_deepseek(prompt, api_config)
        llm_elapsed = time.perf_counter() - llm_start
        
        elapsed_time = query_elapsed + llm_elapsed
        
        if show_logs:
            print(
                f"[Multi-Hop] {index}/{len(samples)} 检索 {query_elapsed:.2f} 秒，"
                f"LLM {llm_elapsed:.2f} 秒，合计 {elapsed_time:.2f} 秒"
            )
        
        predictions.append({
            "id": sample.get("uid", sample.get("id", index)),
            "claim": claim,
            "gold_label": sample["label"].lower() if "label" in sample else sample.get("gold_label", "unsupported"),
            "pred_label": result["label"],
            "method": "multi_hop",
            "reason": result["reason"],
            "chain": chain,
            "retrieved_evidence": [
                f"{item['title']} [sentence {item['sentence_id']}]: {item['text']}"
                for item in unique_evidence
            ],
            "elapsed_time": elapsed_time,
            "retrieval_time": query_elapsed,
            "llm_time": llm_elapsed,
            "raw_output": result["raw_output"],
        })
    
    return predictions


def extract_entities_for_multi_hop(claim: str) -> List[str]:
    """
    从 claim 中提取实体，用于多跳推理
    
    Args:
        claim: 待验证的陈述
    
    Returns:
        实体列表
    """
    import re
    
    # 提取大写开头的实体（专有名词）
    entities = re.findall(r"[A-Z][A-Za-z0-9'._-]*(?:\s+[A-Z][A-Za-z0-9'._-]*)*", claim)
    
    # 清理实体
    cleaned = []
    for entity in entities:
        entity = entity.strip(" .,;:!?\"'")
        if len(entity) >= 2 and entity.lower() not in {"the", "and", "or", "but", "is", "are", "was", "were"}:
            cleaned.append(entity)
    
    # 去重但保持顺序
    seen = set()
    result = []
    for entity in cleaned:
        if entity not in seen:
            seen.add(entity)
            result.append(entity)
    
    return result[:5]  # 最多提取5个实体


def build_multi_hop_prompt(claim: str, chain: List[str], evidence_list: List[dict]) -> str:
    """
    构建多跳推理验证的提示词
    
    Args:
        claim: 待验证的陈述
        chain: 推理链步骤
        evidence_list: 证据列表
    
    Returns:
        格式化的提示词
    """
    if evidence_list:
        evidence_text = "\n".join(
            f"[{index + 1}] {item['title']} [sentence {item['sentence_id']}]: {item['text']}"
            for index, item in enumerate(evidence_list)
        )
    else:
        evidence_text = "没有检索到相关证据。"
    
    chain_text = ""
    if chain:
        chain_text = "\n推理链步骤：\n" + "\n".join(
            f"{i+1}. {step}" for i, step in enumerate(chain)
        )
    
    return f"""
你是一个多跳推理专家。请根据提供的证据进行多跳推理，验证以下陈述的正确性。

任务说明：
- 多跳推理需要将多个证据片段组合起来才能得出结论
- 某些证据可能单独无法证明或反驳陈述，但组合起来可以

判断规则：
1. correct：通过多跳推理，证据组合起来支持陈述
2. incorrect：通过多跳推理，证据组合起来反驳陈述
3. insufficient：证据不足以完成多跳推理，无法判断

输出格式（JSON）：
{{"label":"correct|incorrect|insufficient","reason":"多跳推理过程简述"}}

陈述 (Claim): {claim}

{chain_text}

证据 (Evidence):
{evidence_text}
""".strip()