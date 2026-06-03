# 大作业二：大模型事实校验系统 - 项目结构说明

## 📋 项目概览

本项目实现了一个完整的大模型事实校验系统，包含基础方法和扩展方法。基础方法从FV文件夹复制而来，扩展方法为新增实现。

---

## 🏗️ 整体架构

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           顶层文件                                         │
│  main.py │ evaluate.py │ summary_metrics.py │
│  README.md │ PROJECT_STATUS.md │ PROJECT_STRUCTURE.md │ requirements.txt   │
│  explore.md │ 大作业二.pdf │ .gitignore                                    │
└────────────────────────────┬────────────────────────────────────────────────┘
                             │
         ┌───────────────────┼───────────────────┐
         ▼                   ▼                   ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│    config/      │ │    methods/     │ │    dataset/     │
│  ├─ config.py   │ │  ├─ llm.py      │ │  ├─ fever.py    │
│  ├─ config_llm.py│ │  ├─ rag.py      │ │  ├─ hover.py    │
│  ├─ config_rag.py│ │  ├─ rag_cot.py  │ │  └─ __init__.py │
│  ├─ config_rag_cot.py│ │  ├─ llm_judge.py │ └─────────────────┘
│  ├─ config_llm_judge.py│ │  ├─ evidence_reranker.py │
│  ├─ config_multi_hop.py│ │  ├─ rag_with_selector.py │
│  ├─ config_rag_with_selector.py│ │  ├─ rag_cot_with_selector.py │
│  └─ config_rag_cot_with_selector.py│ │  └─ __init__.py │
└─────────────────┘ └─────────────────┘
         │                   │                   │
         ▼                   ▼                   ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│  evaluation/    │ │     data/       │ │     hover/      │
│  ├─ metrics.py  │ │  └─ fever/      │ │  ├─ hover_dev_  │
│  ├─ error_analysis.py │    ├─ wiki-pages/   │    release_v1.1.json │
│  ├─ report_generator.py│    ├─ chroma_db/   │  ├─ hover_train_   │
│  └─ __init__.py │    ├─ shared_task_dev.jsonl│    release_v1.1.json │
└─────────────────┘    ├─ train.jsonl    │  └─ hover_test_    │
                       └─ .gitkeep       │    release_v1.1.json │
                                         └─────────────────┘
         │                   │
         ▼                   ▼
┌─────────────────┐ ┌─────────────────┐
│    outputs/     │ │     tests/      │
│  ├─ 50/         │ │  └─ fixtures/   │
│  ├─ 100/        │ │      ├─ wiki_mini/│
│  └─ .gitkeep    │ │      ├─ fever_sample.jsonl│
└─────────────────┘ │      └─ wiki_title_index.json│
                    └─────────────────┘
         │
         ▼
┌─────────────────┐
│      FV/        │  (原始版本参考)
│  ├─ main.py     │
│  ├─ config.py   │
│  ├─ methods/    │
│  ├─ dataset/    │
│  ├─ evaluation/ │
│  └─ outputs/    │
└─────────────────┘
```

---

## 📁 文件结构与功能说明

### 1. 顶层文件

| 文件 | 功能 | 说明 |
|------|------|------|
| `main.py` | 主入口脚本 | 根据命令行参数运行指定的事实校验方法 |
| `evaluate.py` | 评估脚本 | 评估预测结果，计算准确率、F1等指标 |
| `summary_metrics.py` | 汇总脚本 | 生成所有方法的性能汇总报告 |
| `README.md` | 项目说明 | 项目介绍和使用指南 |
| `PROJECT_STATUS.md` | 项目状态 | 开发进度和完成情况 |
| `PROJECT_STRUCTURE.md` | 结构文档 | 项目结构详细说明（本文件） |
| `requirements.txt` | 依赖列表 | Python依赖包清单 |
| `explore.md` | 探索笔记 | 数据探索和实验记录 |
| `大作业二.pdf` | 作业文档 | 大作业要求和说明文档 |
| `.gitignore` | Git配置 | Git忽略文件列表 |
| `hover_dev_release_v1.1.zip` | HoVer数据集压缩包 | HoVer数据集原始压缩文件 |

### 2. 配置文件模块 (config/)

| 文件 | 功能 | 对应方法 |
|------|------|----------|
| `config.py` | 默认配置文件 | 通用默认配置（API、RAG、数据集参数） |
| `config_llm.py` | LLM直接判断方法配置 | llm |
| `config_rag.py` | RAG检索增强方法配置 | rag |
| `config_rag_cot.py` | RAG+CoT方法配置 | rag_cot |
| `config_llm_judge.py` | LLM-as-a-Judge方法配置 | llm_judge |
| `config_multi_hop.py` | Multi-Hop多跳推理配置 | multi_hop |
| `config_rag_with_selector.py` | RAG+选择器方法配置 | rag_with_selector |
| `config_rag_cot_with_selector.py` | RAG+CoT+选择器方法配置 | rag_cot_with_selector |

### 3. 核心方法模块 (methods/)

| 文件 | 方法名称 | 实现功能 | 类型 |
|------|----------|----------|------|
| `llm.py` | LLM直接判断 | 使用DeepSeek大模型直接对陈述进行事实校验 | **基础** |
| `rag.py` | RAG检索增强 | BM25检索维基百科证据 + LLM推理 | **基础** |
| `rag_cot.py` | RAG+CoT | 在RAG基础上增加思维链提示，逐步推理 | **基础** |
| `llm_judge.py` | LLM-as-a-Judge | 将证据与claim配对，让LLM判断一致性 | **扩展** |
| `evidence_reranker.py` | 自动证据选择器 | 支持证据重排序，提升证据质量 | **扩展** |
| `rag_with_selector.py` | RAG+选择器 | RAG基础上增加自动证据选择器 | **扩展** |
| `rag_cot_with_selector.py` | RAG+CoT+选择器 | RAG+CoT基础上增加自动证据选择器 | **扩展** |
| `__init__.py` | 包初始化 | 将methods设为Python包 |

### 4. 数据集模块 (dataset/)

| 文件 | 功能 | 支持数据集 |
|------|------|------------|
| `fever.py` | FEVER数据集加载、解析、格式化 | FEVER shared_task_dev.jsonl, train.jsonl |
| `hover.py` | HoVer数据集加载、多跳证据解析 | HoVer dev/train/test_release_v1.1.json |
| `__init__.py` | 包初始化 | 将dataset设为Python包 |

### 5. 评估模块 (evaluation/)

| 文件 | 功能 | 说明 |
|------|------|------|
| `metrics.py` | 计算评估指标 | 准确率、精确率、召回率、F1、混淆矩阵 |
| `error_analysis.py` | 错误分析 | 错误案例分类、误差分析 |
| `report_generator.py` | 报告生成器 | 生成综合分析报告 |
| `__init__.py` | 包初始化 | 将evaluation设为Python包 |

### 6. 数据存储

#### data/fever/
| 路径 | 内容 | 用途 |
|------|------|------|
| `data/fever/shared_task_dev.jsonl` | FEVER验证集，含claim、gold_label、evidence | 基础任务测试数据 |
| `data/fever/train.jsonl` | FEVER训练集 | 模型训练数据 |
| `data/fever/wiki-pages/` | 维基百科页面jsonl文件（共109个文件） | RAG检索知识库 |
| `data/fever/wiki-pages/_title_index.json` | 标题索引文件 | BM25检索索引 |
| `data/fever/wiki-pages/_title_lookup_index.json` | 标题查找索引 | 快速标题定位 |
| `data/fever/chroma_db/` | Chroma向量数据库 | 稠密检索支持 |
| `data/fever/chroma_db/fever_pages_full_pages_s8_fNone_pNone.sqlite3` | Chroma数据库文件 | SQLite存储的向量数据 |
| `data/fever/.gitkeep` | Git占位文件 | 保持目录结构 |

#### hover/
| 路径 | 内容 | 用途 |
|------|------|------|
| `hover/hover_dev_release_v1.1.json` | HoVer多跳推理验证集 | 多跳任务测试数据 |
| `hover/hover_train_release_v1.1.json` | HoVer多跳推理训练集 | 多跳任务训练数据 |
| `hover/hover_test_release_v1.1.json` | HoVer多跳推理测试集 | 多跳任务测试数据 |

### 7. 测试模块 (tests/)

| 路径 | 内容 | 用途 |
|------|------|------|
| `tests/fixtures/` | 测试用例数据目录 | 单元测试支持 |
| `tests/fixtures/wiki_mini/` | 迷你维基百科数据 | 检索测试支持（2个文件） |
| `tests/fixtures/wiki_mini/_title_index.json` | 迷你维基标题索引 | 测试用索引 |
| `tests/fixtures/wiki_mini/_title_lookup_index.json` | 迷你维基标题查找索引 | 测试用索引 |
| `tests/fixtures/wiki_mini/wiki-001.jsonl` | 迷你维基数据文件1 | 测试数据 |
| `tests/fixtures/wiki_mini/wiki-002.jsonl` | 迷你维基数据文件2 | 测试数据 |
| `tests/fixtures/fever_sample.jsonl` | FEVER样本数据 | 数据加载测试 |
| `tests/fixtures/wiki_title_index.json` | 维基标题索引 | 测试用索引 |

### 8. 输出文件 (outputs/)

#### outputs/50/ (50样本规模输出)
| 文件模式 | 内容 | 生成者 |
|----------|------|--------|
| `llm_predictions.json` | LLM方法预测结果 | main.py |
| `llm_metrics.json` | LLM方法评估指标 | evaluate.py |
| `llm_time.json` | LLM方法运行时间 | main.py |
| `rag_predictions.json` | RAG方法预测结果 | main.py |
| `rag_metrics.json` | RAG方法评估指标 | evaluate.py |
| `rag_time.json` | RAG方法运行时间 | main.py |
| `rag_cot_predictions.json` | RAG+CoT方法预测结果 | main.py |
| `rag_cot_metrics.json` | RAG+CoT方法评估指标 | evaluate.py |
| `rag_cot_time.json` | RAG+CoT方法运行时间 | main.py |
| `llm_judge_predictions.json` | LLM-as-a-Judge方法预测结果 | main.py |
| `llm_judge_metrics.json` | LLM-as-a-Judge方法评估指标 | evaluate.py |
| `llm_judge_time.json` | LLM-as-a-Judge方法运行时间 | main.py |
| `multi_hop_predictions.json` | Multi-Hop方法预测结果 | main.py |
| `multi_hop_metrics.json` | Multi-Hop方法评估指标 | evaluate.py |
| `multi_hop_time.json` | Multi-Hop方法运行时间 | main.py |
| `rag_with_selector_predictions.json` | RAG+选择器方法预测结果 | main.py |
| `rag_with_selector_metrics.json` | RAG+选择器方法评估指标 | evaluate.py |
| `rag_with_selector_time.json` | RAG+选择器方法运行时间 | main.py |
| `rag_cot_with_selector_predictions.json` | RAG+CoT+选择器方法预测结果 | main.py |
| `rag_cot_with_selector_metrics.json` | RAG+CoT+选择器方法评估指标 | evaluate.py |
| `rag_cot_with_selector_time.json` | RAG+CoT+选择器方法运行时间 | main.py |

#### outputs/100/ (100样本规模输出)
| 文件模式 | 内容 | 生成者 |
|----------|------|--------|
| `{method}_predictions.json` | 各方法预测结果（claim、pred_label、evidence等） | main.py |
| `{method}_metrics.json` | 各方法评估指标（准确率、精确率、召回率、F1） | evaluate.py |
| `{method}_time.json` | 各方法运行时间统计 | main.py |

#### 根目录输出
| 文件 | 内容 | 生成者 |
|------|------|--------|
| `all_metrics_merged.json` | 所有指标合并结果 | merge_metrics.py |
| `.gitkeep` | Git占位文件 | 保持目录结构 |

### 9. FV文件夹（原始版本参考）

FV文件夹包含原始的基础方法实现，作为参考基准，**不可修改**：

| 路径 | 内容 | 说明 |
|------|------|------|
| `FV/main.py` | 原始主入口 | 原始基础方法运行脚本 |
| `FV/config.py` | 原始配置文件 | 原始配置 |
| `FV/methods/llm.py` | 原始LLM方法 | 基础LLM直接判断 |
| `FV/methods/rag.py` | 原始RAG方法 | 基础RAG检索增强 |
| `FV/methods/rag_cot.py` | 原始RAG+CoT方法 | 基础RAG+CoT思维链 |
| `FV/methods/__init__.py` | 包初始化 | 将methods设为Python包 |
| `FV/dataset/fever.py` | 原始FEVER数据集加载 | 基础数据加载 |
| `FV/dataset/__init__.py` | 包初始化 | 将dataset设为Python包 |
| `FV/evaluation/metrics.py` | 原始评估指标计算 | 基础指标计算 |
| `FV/evaluation/__init__.py` | 包初始化 | 将evaluation设为Python包 |
| `FV/data/fever/chroma_db/` | 原始Chroma数据库 | 向量数据库 |
| `FV/outputs/` | 原始输出目录 | 基础方法运行结果 |
| `FV/tests/` | 原始测试目录 | 单元测试 |
| `FV/test_dataset.py` | 数据集测试 | 数据加载测试 |
| `FV/test_pipeline.py` | 流程测试 | 端到端流程测试 |
| `FV/test_rag_chromadb.py` | ChromaDB测试 | 稠密检索测试 |
| `FV/.gitignore` | Git配置 | Git忽略文件列表 |
| `FV/README.md` | 原始说明 | 原始项目说明 |
| `FV/PROJECT_STATUS.md` | 原始状态 | 原始项目状态 |
| `FV/requirements.txt` | 原始依赖 | Python依赖包清单 |
| `FV/explore.md` | 原始探索笔记 | 数据探索记录 |

---

## 🔄 文件间调用关系

```
main.py
    │
    ├──▶ config/config_{method}.py（加载方法特定配置）
    │         └── 若不存在则回退到 config/config.py
    │
    ├──▶ dataset/fever.py（加载FEVER数据集）
    ├──▶ dataset/hover.py（加载HoVer数据集）
    │
    ├──▶ methods/llm.py（LLM方法）
    ├──▶ methods/rag.py（RAG方法）
    ├──▶ methods/rag_cot.py（RAG+CoT方法）
    ├──▶ methods/llm_judge.py（LLM-as-a-Judge方法）
    │         └──▶ methods/evidence_reranker.py（自动证据选择）
    ├──▶ methods/rag_with_selector.py（RAG+选择器方法）
    │         └──▶ methods/evidence_reranker.py（自动证据选择）
    └──▶ methods/rag_cot_with_selector.py（RAG+CoT+选择器方法）
              └──▶ methods/evidence_reranker.py（自动证据选择）

evaluate.py
    │
    ├──▶ evaluation/metrics.py（计算评估指标）
    ├──▶ evaluation/error_analysis.py（错误分析）
    └──▶ evaluation/report_generator.py（生成报告）

summary_metrics.py
    │
    └──▶ 读取 outputs/*_metrics.json（汇总所有方法指标）

merge_metrics.py
    │
    └──▶ 读取 outputs/**/*_metrics.json（递归合并所有指标文件）
```

---

## 📊 方法对比与任务对应

| 方法 | 类型 | 核心特点 | 证据使用 | 配置文件 |
|------|------|----------|----------|----------|
| **LLM** | 基础 | 直接调用大模型，无需检索 | ❌ 无证据 | config_llm.py |
| **RAG** | 基础 | BM25检索维基百科证据 | ✅ 单步检索 | config_rag.py |
| **RAG+CoT** | 基础 | RAG基础上增加思维链提示 | ✅ 单步检索+推理链 | config_rag_cot.py |
| **LLM-as-a-Judge** | 扩展 | 将证据与claim配对，LLM判断一致性 | ✅ 证据作为输入 | config_llm_judge.py |
| **Multi-Hop** | 扩展 | 多跳推理，处理复杂陈述 | ✅ 多步检索 | config_multi_hop.py |
| **RAG+Selector** | 扩展 | RAG基础上增加证据重排序 | ✅ 检索+重排序 | config_rag_with_selector.py |
| **RAG+CoT+Selector** | 扩展 | RAG+CoT基础上增加证据重排序 | ✅ 检索+推理链+重排序 | config_rag_cot_with_selector.py |

---

## 🎯 快速上手指南

### 运行单个方法
```bash
# 运行方法（指定方法名称）
python main.py --method llm
python main.py --method rag
python main.py --method rag_cot
python main.py --method llm_judge
python main.py --method multi_hop
python main.py --method rag_with_selector
python main.py --method rag_cot_with_selector

# 指定样本数量
python main.py --method rag --limit 100

# 交互模式（不指定参数）
python main.py
```

### 合并所有指标文件
```bash
python merge_metrics.py
```

### 生成汇总报告
```bash
python summary_metrics.py
```

---

## 📝 配置说明 (config/*.py)

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `method` | 运行方法 | rag |
| `limit` | 处理样本数量 | 50 |
| `top_k` | 检索证据数量 | 7 |
| `knowledge_path` | 知识库路径 | data/fever/wiki-pages |
| `api_key` | DeepSeek API Key | 需配置 |
| `input_path` | 输入数据集路径 | data/fever/shared_task_dev.jsonl |
| `dataset_name` | 数据集名称 | fever |
| `output_path` | 输出路径（可选） | outputs/{method}_predictions.json |
| `time_output_path` | 时间输出路径（可选） | outputs/{method}_time.json |

---

## ✅ 已完成功能清单

基础方法（来自FV文件夹）：
- [x] LLM直接判断
- [x] RAG检索增强
- [x] RAG+CoT思维链

扩展方法（新增实现）：
- [x] LLM-as-a-Judge
- [x] Multi-Hop多跳推理
- [x] RAG+证据选择器
- [x] RAG+CoT+证据选择器

工具与报告：
- [x] 综合对比报告生成 (summary_metrics.py)
- [x] 指标文件合并工具 (merge_metrics.py)
- [x] API调用重试机制
- [x] 错误分析模块 (error_analysis.py)
- [x] 报告生成器 (report_generator.py)

数据集支持：
- [x] FEVER数据集
- [x] HoVer数据集

---

## 📁 目录结构总览

```
d:\FV123/
├── FV/                           # 原始版本参考（不可修改）
│   ├── data/fever/chroma_db/     # 原始Chroma数据库
│   ├── dataset/                  # 原始数据集模块
│   ├── evaluation/               # 原始评估模块
│   ├── methods/                  # 原始方法模块
│   ├── outputs/                  # 原始输出
│   ├── tests/                    # 原始测试
│   └── ...
├── config/                       # 配置文件目录
│   ├── config.py                 # 默认配置
│   ├── config_llm.py             # LLM配置
│   ├── config_rag.py             # RAG配置
│   ├── config_rag_cot.py         # RAG+CoT配置
│   ├── config_llm_judge.py       # LLM-as-a-Judge配置
│   ├── config_multi_hop.py       # Multi-Hop配置
│   ├── config_rag_with_selector.py # RAG+选择器配置
│   └── config_rag_cot_with_selector.py # RAG+CoT+选择器配置
├── data/fever/                   # FEVER数据集
│   ├── wiki-pages/               # 维基百科知识库（109个文件）
│   ├── chroma_db/                # Chroma向量数据库
│   ├── shared_task_dev.jsonl     # FEVER验证集
│   └── train.jsonl               # FEVER训练集
├── dataset/                      # 数据集模块
│   ├── fever.py                  # FEVER数据加载
│   ├── hover.py                  # HoVer数据加载
│   └── __init__.py
├── evaluation/                   # 评估模块
│   ├── metrics.py                # 指标计算
│   ├── error_analysis.py         # 错误分析
│   ├── report_generator.py       # 报告生成
│   └── __init__.py
├── hover/                        # HoVer数据集
│   ├── hover_dev_release_v1.1.json
│   ├── hover_train_release_v1.1.json
│   └── hover_test_release_v1.1.json
├── methods/                      # 核心方法模块
│   ├── llm.py                    # LLM方法
│   ├── rag.py                    # RAG方法
│   ├── rag_cot.py                # RAG+CoT方法
│   ├── llm_judge.py              # LLM-as-a-Judge方法
│   ├── evidence_reranker.py      # 证据选择器
│   ├── rag_with_selector.py      # RAG+选择器方法
│   ├── rag_cot_with_selector.py  # RAG+CoT+选择器方法
│   └── __init__.py
├── outputs/                      # 输出目录
│   ├── 50/                       # 50样本规模输出
│   ├── 100/                      # 100样本规模输出
│   └── .gitkeep
├── tests/                        # 测试模块
│   └── fixtures/                 # 测试用例
├── main.py                       # 主入口
├── evaluate.py                   # 评估脚本
├── summary_metrics.py            # 汇总脚本
├── README.md                     # 项目说明
├── PROJECT_STATUS.md             # 项目状态
├── PROJECT_STRUCTURE.md          # 结构文档
├── requirements.txt              # 依赖列表
├── explore.md                    # 探索笔记
└── 大作业二.pdf                  # 作业文档
```