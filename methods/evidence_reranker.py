from __future__ import annotations

import math
from typing import Any, List, Tuple


def bm25_score(
    query_tokens: List[str],
    doc_tokens: List[str],
    k1: float = 1.5,
    b: float = 0.75,
    avg_doc_len: float = 200.0
) -> float:
    """
    BM25 相似度计算
    
    Args:
        query_tokens: 查询词项列表
        doc_tokens: 文档词项列表
        k1: 词频饱和参数
        b: 文档长度归一化参数
        avg_doc_len: 平均文档长度
    
    Returns:
        BM25 分数
    """
    doc_len = len(doc_tokens)
    score = 0.0
    
    # 统计文档词频
    doc_tf = {}
    for token in doc_tokens:
        doc_tf[token] = doc_tf.get(token, 0) + 1
    
    for token in query_tokens:
        if token not in doc_tf:
            continue
        
        tf = doc_tf[token]
        numerator = tf * (k1 + 1)
        denominator = tf + k1 * (1 - b + b * doc_len / avg_doc_len)
        score += math.log(numerator / denominator)
    
    return score


def dense_retrieval_score(
    query_embedding: List[float],
    doc_embedding: List[float]
) -> float:
    """
    稠密检索相似度计算（余弦相似度）
    
    Args:
        query_embedding: 查询向量
        doc_embedding: 文档向量
    
    Returns:
        余弦相似度分数
    """
    dot_product = sum(q * d for q, d in zip(query_embedding, doc_embedding))
    query_norm = math.sqrt(sum(q * q for q in query_embedding))
    doc_norm = math.sqrt(sum(d * d for d in doc_embedding))
    
    if query_norm == 0 or doc_norm == 0:
        return 0.0
    
    return dot_product / (query_norm * doc_norm)


def hybrid_reranking(
    evidences: List[dict],
    claim: str,
    bm25_weight: float = 0.5,
    dense_weight: float = 0.5
) -> List[dict]:
    """
    混合重排序：BM25 + Dense Retrieval
    
    Args:
        evidences: 证据列表，每个证据包含 text 和可选的 embedding
        claim: 查询陈述
        bm25_weight: BM25 权重
        dense_weight: 稠密检索权重
    
    Returns:
        重排序后的证据列表
    """
    claim_tokens = tokenize(claim)
    
    scored_evidences = []
    for evidence in evidences:
        text = str(evidence.get("text", ""))
        text_tokens = tokenize(text)
        
        # BM25 分数
        bm25 = bm25_score(claim_tokens, text_tokens)
        
        # Dense 分数（如果有嵌入向量）
        dense = 0.0
        if "embedding" in evidence:
            dense = dense_retrieval_score(
                evidence.get("query_embedding", []),
                evidence["embedding"]
            )
        
        # 混合分数
        combined_score = bm25_weight * bm25 + dense_weight * dense
        
        scored_evidences.append({
            **evidence,
            "bm25_score": bm25,
            "dense_score": dense,
            "combined_score": combined_score
        })
    
    # 按综合分数排序
    scored_evidences.sort(key=lambda x: x["combined_score"], reverse=True)
    
    return scored_evidences


def tokenize(text: str) -> List[str]:
    """简单分词"""
    import re
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", text.lower())
    return [token for token in cleaned.split() if len(token) > 1]


class EvidenceSelector:
    """自动证据选择器"""
    
    def __init__(self, method: str = "bm25"):
        """
        Args:
            method: 选择方法，可选值: "bm25", "dense", "hybrid"
        """
        self.method = method.lower()
        self.embedding_model = None
        
        if self.method in ["dense", "hybrid"]:
            self._load_embedding_model()
    
    def _load_embedding_model(self):
        """加载 Sentence-BERT 模型"""
        try:
            import socket
            original_timeout = socket.getdefaulttimeout()
            socket.setdefaulttimeout(30)
            
            from sentence_transformers import SentenceTransformer
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            
            socket.setdefaulttimeout(original_timeout)
        except ImportError:
            print("警告：sentence-transformers 未安装，将使用 BM25 方法")
            self.method = "bm25"
        except Exception as e:
            print(f"警告：无法加载 Sentence-BERT 模型 ({e})，将使用 BM25 方法")
            self.method = "bm25"
    
    def select(self, claim: str, candidates: List[dict], top_k: int = 5) -> List[dict]:
        """
        从候选证据中选择最相关的 top_k 条
        
        Args:
            claim: 待验证的陈述
            candidates: 候选证据列表
            top_k: 返回的证据数量
        
        Returns:
            排序后的证据列表
        """
        if not candidates:
            return []
        
        # 如果候选数量少于或等于top_k，直接返回所有候选
        if len(candidates) <= top_k:
            return candidates
        
        if self.method == "bm25":
            return self._select_bm25(claim, candidates, top_k)
        elif self.method == "dense":
            return self._select_dense(claim, candidates, top_k)
        else:
            return self._select_hybrid(claim, candidates, top_k)
    
    def _select_bm25(self, claim: str, candidates: List[dict], top_k: int) -> List[dict]:
        """使用 BM25 选择证据"""
        claim_tokens = tokenize(claim)
        avg_doc_len = sum(len(tokenize(str(c.get("text", "")))) for c in candidates) / len(candidates)
        
        scored = []
        for candidate in candidates:
            text = str(candidate.get("text", ""))
            text_tokens = tokenize(text)
            score = bm25_score(claim_tokens, text_tokens, avg_doc_len=avg_doc_len)
            scored.append({**candidate, "score": score})
        
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]
    
    def _select_dense(self, claim: str, candidates: List[dict], top_k: int) -> List[dict]:
        """使用稠密检索选择证据"""
        if not self.embedding_model:
            return self._select_bm25(claim, candidates, top_k)
        
        query_embedding = self.embedding_model.encode(claim)
        
        scored = []
        for candidate in candidates:
            text = str(candidate.get("text", ""))
            doc_embedding = self.embedding_model.encode(text)
            score = dense_retrieval_score(query_embedding, doc_embedding)
            scored.append({**candidate, "score": score})
        
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]
    
    def _select_hybrid(self, claim: str, candidates: List[dict], top_k: int) -> List[dict]:
        """使用混合方法选择证据"""
        claim_tokens = tokenize(claim)
        avg_doc_len = sum(len(tokenize(str(c.get("text", "")))) for c in candidates) / len(candidates)
        
        if self.embedding_model:
            query_embedding = self.embedding_model.encode(claim)
        else:
            query_embedding = None
        
        scored = []
        for candidate in candidates:
            text = str(candidate.get("text", ""))
            text_tokens = tokenize(text)
            
            # BM25 分数
            bm25 = bm25_score(claim_tokens, text_tokens, avg_doc_len=avg_doc_len)
            
            # Dense 分数
            if query_embedding is not None:
                doc_embedding = self.embedding_model.encode(text)
                dense = dense_retrieval_score(query_embedding, doc_embedding)
            else:
                dense = 0.0
            
            # 归一化并混合
            combined = 0.5 * bm25 + 0.5 * dense
            scored.append({
                **candidate,
                "bm25_score": bm25,
                "dense_score": dense,
                "score": combined
            })
        
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]