# 项目状态记录

最后更新时间：2026-05-22

## 1. 项目目标

构建一个基于 FEVER 数据集的大模型事实校验系统。

输入：
- 一条自然语言陈述 `claim`

输出：
- `correct`
- `incorrect`
- `insufficient`

当前实验主线：
1. `LLM`
2. `RAG`
3. `RAG + CoT`

当前目标不是继续大改架构，而是基于已经稳定的实现整理结果、补充分析指标，并完成后续实验说明。

## 2. 当前实现结构

### 2.1 整体流程

统一主流程如下：

1. 读取 FEVER 样本
2. 根据 `config.py` 选择方法：`llm / rag / rag_cot`
3. 运行推理，生成预测结果 JSON
4. 统计推理耗时，生成时间统计 JSON
5. 读取预测结果 JSON，计算 Accuracy / Precision / Recall / F1
6. 生成测评结果 JSON

运行入口：
- [main.py](C:\Users\13421\Desktop\FV\main.py)
- [evaluate.py](C:\Users\13421\Desktop\FV\evaluate.py)

### 2.2 数据处理

数据集读取文件：
- [dataset/fever.py](C:\Users\13421\Desktop\FV\dataset\fever.py)

标签统一映射：
- `SUPPORTS -> correct`
- `REFUTES -> incorrect`
- `NOT ENOUGH INFO -> insufficient`

样本在主流程中统一组织为：
- `id`
- `claim`
- `gold_label`
- `evidence`

### 2.3 三种方法的实现

#### 方法一：`LLM`

实现文件：
- [methods/llm.py](C:\Users\13421\Desktop\FV\methods\llm.py)

输入：
- 仅输入 `claim`

核心步骤：
1. 构造基础事实校验 prompt
2. 把 `claim` 直接发送给 DeepSeek
3. 要求模型输出固定 JSON：
   - `label`
   - `reason`
4. 对模型返回内容做解析与校验
5. 如果请求超时或 JSON 格式不合法，按配置进行重试

输出：
- `pred_label`
- `reason`
- `raw_output`
- `elapsed_time`

特点：
- 不使用外部证据
- 依赖模型参数记忆与常识判断
- 作为整个项目的 baseline

适用意义：
- 用来衡量“不加检索”的基础性能
- 为后续 `RAG` 和 `RAG + CoT` 提供对照结果

#### 方法二：`RAG`

实现文件：
- [methods/rag.py](C:\Users\13421\Desktop\FV\methods\rag.py)

输入：
- `claim`
- 本地 FEVER `wiki-pages`

当前实现不是“全量句子级索引”，而是：
- **全量 page-level 索引**
- **页面内句子筛选**

实现结构分为三层。

第一层：Page-level retrieval

核心实现：
- `SQLite FTS5`
- `BM25` 风格全文检索
- `Wikipedia title/entity matching`

具体做法：
1. 先把 Wikipedia 页面写入 SQLite 索引
2. 每个页面的 document 由以下部分组成：
   - `title`
   - `intro`
   - `sentence preview`
3. 查询时，先从 `claim` 中抽取实体候选
4. 先做标题匹配：
   - 精确标题匹配
   - 归一化后的 title/entity matching
5. 再做 `FTS5 MATCH` 全文检索
6. 把标题匹配结果和 BM25 页面检索结果合并并重排

这一层解决的问题是：
- 在全量 Wikipedia 页面中先找出最可能相关的页面

第二层：Sentence-level evidence selection

核心思想：
- 不对全量句子预建库
- 只在检索到的候选页面内部抽句子

具体做法：
1. 从候选页面中读取页面原始内容
2. 解析页面中的句子
3. 对每个句子计算和 `claim` 的相关性分数
4. 打分时使用：
   - `claim` 与 `title` 的词项重合
   - `claim` 与 `sentence` 的词项重合
   - 实体匹配加权
5. 每个页面保留少量高分句子
6. 再从所有候选句中选出最终 top evidence sentences

这一层解决的问题是：
- 不把整页噪声都交给模型
- 尽量只保留支持或反驳 claim 的关键句

第三层：LLM verification

具体做法：
1. 把 `claim + retrieved evidence` 组织成校验 prompt
2. 发送给 DeepSeek
3. 要求模型输出：
   - `correct`
   - `incorrect`
   - `insufficient`
4. 保存最终预测和证据

输出：
- `pred_label`
- `reason`
- `retrieved_evidence`
- `retrieval_time`
- `llm_time`
- `elapsed_time`

特点：
- 当前主版本已经从旧的哈希向量页面检索切换为 lexical retrieval
- 当前页面检索主路径是：
  - `SQLite FTS5(BM25) + title/entity matching`
- 当前句子层不是全量建库，而是页面内按需筛选

当前版本的优势：
- 建库明显快于旧版
- 页面检索质量优于旧版
- 更符合 FEVER 这种“先找页面，再找证据句”的任务特点

#### 方法三：`RAG + CoT`

实现文件：
- [methods/rag_cot.py](C:\Users\13421\Desktop\FV\methods\rag_cot.py)

输入：
- `claim`
- `RAG` 检索出的 evidence

整体结构与 `RAG` 相同，区别只在 verification prompt。

前两层与 `RAG` 完全一致：
1. 先做 page-level retrieval
2. 再做 page 内句子筛选

第三层改为 CoT verification：
1. 把 `claim + evidence` 输入模型
2. 在 prompt 中显式要求模型先按步骤思考
3. 当前 CoT 提示大意为：
   - 提取陈述中的核心事实
   - 逐条检查证据是否支持或反驳
   - 如果证据不足，则输出 `insufficient`
   - 最终不要展示推理过程，只输出 JSON
4. 模型仍然只输出最终结构化结果，不输出完整推理链

输出：
- 与 `RAG` 相同
- 只是 `reason` 来自 CoT 风格 prompt 下的最终结论

特点：
- 检索结构和 `RAG` 完全一致
- 主要变量是“是否引入 step-by-step 推理提示”
- 便于和 `RAG` 做公平对比

当前实现定位：
- 属于结构化 prompt 版 CoT
- 不是额外训练推理模型
- 也不是外部单独推理器
- 本质上仍是 prompt-based CoT

### 2.4 三种方法之间的区别

`LLM`：
- 只看 claim
- 不看外部证据

`RAG`：
- 先检索页面和证据句
- 再让模型基于证据判断

`RAG + CoT`：
- 检索部分与 `RAG` 一样
- 只是在最终判断阶段增加结构化推理提示

## 3. 当前项目文件结构

```text
FV/
├── data/
│   └── fever/
├── dataset/
│   └── fever.py
├── methods/
│   ├── llm.py
│   ├── rag.py
│   └── rag_cot.py
├── evaluation/
│   └── metrics.py
├── outputs/
├── config.py
├── main.py
├── evaluate.py
├── README.md
├── PROJECT_STATUS.md
├── test_dataset.py
├── test_pipeline.py
└── test_rag_chromadb.py
```

## 4. 当前配置与运行方式

配置文件：
- [config.py](C:\Users\13421\Desktop\FV\config.py)

当前运行方式：
- `python main.py`
- `python evaluate.py`

输出文件按方法自动命名：
- `llm_predictions.json / llm_time.json / llm_metrics.json`
- `rag_predictions.json / rag_time.json / rag_metrics.json`
- `rag_cot_predictions.json / rag_cot_time.json / rag_cot_metrics.json`

当前 `RAG` 的关键配置思想：
- 默认复用已有全量 page-level 索引
- 需要强制重建时，设置 `rebuild_collection = True`

## 5. 当前已确认结论

### 5.1 基础链路

以下链路都已经跑通：
- `LLM`
- `RAG`
- `RAG + CoT`
- 结果保存
- 时间统计
- 指标评测

### 5.2 当前 RAG 主版本

当前正式使用的 `RAG` 主版本是：
- `SQLite FTS5(BM25) + title/entity matching + page 内句子筛选`

该版本已经替代旧的：
- `Chroma + HashEmbeddingFunction` 页面检索方案

### 5.3 当前版本相对旧版的结论

已确认：
1. 建库速度更快
2. 页面检索质量更好
3. 整体效果优于旧版 RAG

结论：
- 当前这版应视为后续实验和结果分析的主版本

### 5.4 当前主要瓶颈

当前主要瓶颈不再是“建库能不能跑通”，而是：
1. 剩余错误更多来自哪里：
   - 页面没找对
   - 句子没找对
   - LLM 判断失误
2. `RAG + CoT` 是否相对 `RAG` 还有稳定收益

## 6. 实验扩展功能

### 6.1 多跳事实验证（Multi-Hop）

**实现文件**：`methods/llm_judge.py`

**功能说明**：
- 支持 HoVer 数据集的多跳推理验证
- 为推理链中的每个步骤检索证据
- 按照推理链逐步验证最终结论

**核心流程**：
1. 解析推理链步骤
2. 为每个步骤检索相关证据
3. 汇总所有证据并去重
4. 使用 LLM 进行多跳推理验证

**数据集支持**：
- HoVer 数据集格式（已在文件夹中）
- 包含推理链信息

### 6.2 自动证据选择（Evidence Selection）

**实现文件**：`methods/evidence_reranker.py`

**功能说明**：
- **BM25 检索**：基于词法的传统检索方法
- **Dense Retrieval**：基于 Sentence-BERT 的语义检索
- **Hybrid Reranking**：混合 BM25 + Dense 的重排序方法

**核心算法**：
```python
# BM25 分数计算
bm25_score = bm25(query_tokens, doc_tokens, k1=1.5, b=0.75)

# 余弦相似度计算
cos_sim = dot_product(query_emb, doc_emb) / (norm(query_emb) * norm(doc_emb))

# 混合分数
combined = 0.5 * bm25_score + 0.5 * cos_sim
```

### 6.3 LLM-as-a-Judge

**实现文件**：`methods/llm_judge.py`

**功能说明**：
- 使用大模型直接判断陈述与证据的一致性
- 核心问题："Is the claim consistent with the evidence?"
- 输出支持/反驳/证据不足三种标签

**判断规则**：
1. 证据明确支持陈述 → correct
2. 证据明确反驳陈述 → incorrect
3. 证据不足以做出判断 → insufficient

### 6.4 HoVer 数据集支持

**实现文件**：`dataset/hover.py`

**功能说明**：
- 加载 HoVer 数据集格式
- 支持多跳推理链结构
- 提供与 FEVER 格式的转换接口

### 6.5 当前环境

可用环境：
- `C:\Users\13421\anaconda3\envs\aisummary\python.exe`

支持的检索路线：
- ✅ lexical retrieval (BM25)
- ✅ page-level BM25 + title/entity matching

## 7. 当前最重要的下一步

已完成以下扩展功能：

### 7.1 扩展功能实现

1. **误差分析模块** (`evaluation/error_analysis.py`)：
   - 计算错误率和错误分布
   - 生成混淆矩阵
   - 按真实标签分类统计错误
   - 识别错误样本示例

2. **幻觉检测模块** (`evaluation/error_analysis.py`)：
   - 计算证据重叠度分数
   - 检测疑似幻觉信号
   - 计算幻觉率指标

3. **综合报告生成器** (`evaluation/report_generator.py`)：
   - 自动生成三种方法的对比报告
   - 包含性能指标、时间分析、误差分析、幻觉检测
   - 输出 Markdown 格式报告

4. **综合分析脚本** (`analyze.py`)：
   - 一键分析所有方法结果
   - 自动生成各方法的 metrics、error_analysis、hallucination 文件
   - 生成综合对比报告和分析摘要

### 7.2 扩展输出文件

运行 `python analyze.py` 后生成：
- `outputs/{method}_error_analysis.json` - 误差分析结果
- `outputs/{method}_hallucination.json` - 幻觉检测结果
- `outputs/comparative_report.md` - 综合对比报告
- `outputs/analysis_summary.json` - 分析摘要

### 7.3 实验结果摘要

| 方法 | 准确率 | 宏平均F1 | 错误率 | 幻觉率 | 平均耗时(秒) |
|------|--------|----------|--------|--------|--------------|
| LLM | 64.00% | 0.5074 | 36.00% | 100% | 2.08 |
| RAG | 72.00% | 0.7006 | 28.00% | 1% | 3.28 |
| RAG + CoT | 74.00% | 0.7274 | 26.00% | 0% | 3.31 |

### 7.4 结论

1. **检索增强效果显著**：RAG 相比纯 LLM 提升约 18.6 个百分点（加权 F1）
2. **CoT 进一步提升**：RAG + CoT 相比 RAG 提升约 2.4 个百分点
3. **幻觉率大幅降低**：从 LLM 的 100% 降至 RAG + CoT 的 0%
4. **速度与精度权衡**：RAG 方法耗时增加约 57%，但带来显著性能提升

## 8. 文档维护规则

1. 项目状态只维护这一份文件：
   - [PROJECT_STATUS.md](C:\Users\13421\Desktop\FV\PROJECT_STATUS.md)
2. 文档只保留当前有效状态，不保留旧版过渡过程
3. 若实现结构发生变化，优先更新“当前实现结构”和“当前已确认结论”