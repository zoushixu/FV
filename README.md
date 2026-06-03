# 大模型事实校验系统

这是一个面向课程大作业的事实校验项目，目标是输入一条自然语言陈述，输出三分类标签：

- `correct`
- `incorrect`
- `insufficient`

当前支持三条实验主线：

- `LLM`
- `RAG`
- `RAG + CoT`

## 课程要求摘要

本项目对应“课程大作业二：大模型事实校验”，核心要求可概括为：

- 理解大模型事实错误与幻觉问题
- 实现一个简单的事实校验系统
- 使用 `FEVER` 数据集进行实验
- 完成至少 `50` 条数据测试
- 至少比较三种方法：
  - 大模型直接判断
  - 检索增强事实校验
  - 基于逐步推理的事实校验
- 统计分类指标：
  - Accuracy
  - Precision
  - Recall
  - F1-score
- 结果需包含代码、结果文件和实验报告

## 项目结构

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

## 运行流程

整个项目采用“两步走”：

1. 运行 `python main.py`
   - 读取数据
   - 按 `config.py` 中设置的方法逐条推理
   - 保存预测结果 JSON
   - 保存推理耗时 JSON
2. 运行 `python evaluate.py`
   - 读取预测结果 JSON
   - 计算 Accuracy、Precision、Recall、F1-score
   - 保存测评结果 JSON

## 当前实现说明

### 1. LLM

- 直接把 `claim` 输入大模型
- 输出 `correct / incorrect / insufficient`
- 适合作为 baseline

### 2. RAG

当前 `RAG` 现在支持两种模式：

1. 局部候选建库
2. 全量预建库

默认已切到**全量页面级预建库模式**。

#### 全量页面级预建库模式

- 直接对 `wiki-pages/` 中全部页面建立索引
- 检索到页面后，再在页面内部筛选句子作为 evidence
- 后续每次只做检索，不再按 claim 临时建库
- 比“全量句子级建库”更稳定，也更适合当前机器条件

#### 局部候选建库模式

如果将 `full_corpus = False`，则会回到原来的局部建库流程：

1. 先根据当前这批 `claim` 找候选 wiki 页面
2. 再对这些候选页面建立局部页面库
4. 对每条 `claim` 检索 `top-k` 证据
5. 将证据和 `claim` 一起交给大模型判断

局部建库的优点是：

- 可以体现 RAG 的完整流程
- 不需要一开始对整个 Wikipedia 全量建库
- 耗时和资源成本更容易控制

### 3. RAG + CoT

- 在 `RAG` 的基础上加入逐步推理提示
- 用于观察 CoT 是否能提升复杂样本判断效果

## 数据集

推荐目录：

```text
data/
  fever/
    train.jsonl
    shared_task_dev.jsonl
    wiki-pages/
```

当前主要使用：

- `shared_task_dev.jsonl`
- `wiki-pages/`

## 配置方式

所有主要参数都写在 [config.py](C:\Users\13421\Desktop\FV\config.py)。

### MAIN_CONFIG

- `dataset_name`：当前数据集名称
- `input_path`：输入数据路径
- `limit`：本次处理多少条数据
- `method`：`llm / rag / rag_cot`

### EVAL_CONFIG

- `input_path`：要测评的预测结果文件
- `output_path`：测评结果保存路径

### RAG_CONFIG

- `knowledge_path`：wiki 页面目录
- `chroma_path`：ChromaDB 保存目录
- `full_corpus`：是否启用全量页面级预建库模式
- `rebuild_collection`：是否重建向量集合
- `build_max_pages`：最多建多少候选页面
- `build_page_fraction`：候选页面抽样比例
- `max_sentences_per_page`：每页最多取多少句进库
- `top_k`：每条 claim 最终检索几条证据

说明：

- `full_corpus = True` 时：
  - `build_page_fraction` 不再用于候选抽样
  - `build_max_wiki_files / build_max_pages` 只作为全量页面建库时的可选上限
- `full_corpus = False` 时：
  - `build_page_fraction` 和 `build_max_pages` 用于控制候选页面建库规模

### API_CONFIG

- `api_key`：DeepSeek API Key
- `model_name`：模型名
- `timeout`：单次请求超时秒数
- `request_retries`：失败重试次数
- `retry_backoff`：重试等待系数

## 输出文件

运行后会在 [outputs](C:\Users\13421\Desktop\FV\outputs) 生成：

- `llm_predictions.json` / `rag_predictions.json` / `rag_cot_predictions.json`
- `llm_time.json` / `rag_time.json` / `rag_cot_time.json`
- `llm_metrics.json` / `rag_metrics.json` / `rag_cot_metrics.json`

## 当前建议

- 如果现在采用全量预建库模式，建议第一次先把：
  - `rebuild_collection = True`
  - 跑完一次完整建库
- 后续重复实验再改成：
  - `rebuild_collection = False`
  - 直接复用已有向量库

## 状态记录

项目的持续状态记录放在：

- [PROJECT_STATUS.md](C:\Users\13421\Desktop\FV\PROJECT_STATUS.md)

后续跨会话继续推进时，优先读取这份文档。  
