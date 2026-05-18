# 参赛者方案 vs 官方 `02_agentic_retrieval_baseline.ipynb` 对比汇总

本文对比对象：

- **官方 baseline**：`Competitions/LLMSwiss/Omnilex-Agentic-Retrieval-Competition-main/notebooks/02_agentic_retrieval_baseline.ipynb`
- **参赛者 notebooks**：`Competitions/LLMSwiss/Competitors/code/` 下各 `.ipynb`（说明文档在同级 `howtodo/*.md`）

---

## 官方 `02_agentic_retrieval_baseline.ipynb` 在做什么（一句话）

**ReAct 风格的多轮 agent**：本地 **GGUF + llama-cpp** 推理，模型在循环里决定调用 `search_laws` / `search_courts` 等工具；底层是 **BM25 索引**（法条 + 判例），最后把检索到的 citation 拼成提交格式。  
特点：**强依赖本地 LLM 推理**、流程是「多轮思考 + 工具调用」，而不是一条固定的向量检索流水线。

---

## 总对比表（按“像不像官方”排序）

| Notebook | 核心范式 | 主要检索 | 精排 / LLM | 输出形态 | 和官方最大差异 |
|---|---|---|---|---|---|
| `llm-agentic-legal-information-retrieval.ipynb` | 工业检索流水线 | BM25（法+判）+ BGE-M3 dense（法） | **BGE CrossEncoder rerank**（双 GPU） | 多 citation `;` 拼接 | **无 ReAct 多轮**；更像“固定 pipeline” |
| `qwen3-embedding-reranker-lb-0-065.ipynb` | 工业检索流水线 | **BM25 + FAISS(IP)**（法）+ BM25（判） | **Qwen3-Reranker**（按正确 causal LM 方式打分） | 多 citation；含 val Macro F1 | **无 ReAct**；强调 instruction-aware embedding + RRF |
| `agentic-rag-fine-tuned-minilm-2-6m-faiss.ipynb` | 研究型长链路 | BM25 + dense + **RRF** + 大规模 **FAISS** | 多阶段实验；含 **hard negative + embedding 微调** | 多版本提交/实验 | **“agentic”偏叙事**；主体是检索+微调，不是 ReAct tool loop |
| `lexicross-english-german-swiss-law.ipynb` | 原型/展示 | **cosine 相似度**（BGE-M3） | 大量 **UMAP/HDBSCAN** 可视化分析 | 早期版本更像 **单条 argmax** | **不是完整竞赛检索系统**；分析与提交混在一起 |
| `utility-swiss-legal-corpus.ipynb` | 数据工程 | 无直接提交 | 无 rerank | 产出 **corpus.parquet + embedding** | **不做 query→citation 推理**；给下游检索用 |
| `perfect-score-with-zero-retrieval.ipynb` | 占位/异常 | 无 | 无 | **格式可疑**（几乎无检索） | **无参考价值** |

---

## 维度拆解：官方 vs 参赛者常见路线

### 1) “Agent” 的含义

- **官方 baseline**：`agent` ≈ **LLM 驱动的 ReAct 循环**（每步可能换 query、换工具、读 observation）。
- **多数参赛者 notebook**：`agentic` 更多是 **RAG/检索编排**（固定步骤：召回→融合→扩展→rerank），**不等价**于官方 ReAct。

### 2) 检索器形态

- **官方**：BM25（自写 `BM25Index` + pickle 缓存），工具封装给 LLM 调用。
- **参赛者**：
  - `bm25s` / 自写 BM25 都有；
  - 常见再加 **FAISS**（dense 快速近邻）；
  - 常见 **RRF** 融合 sparse/dense。

### 3) 跨语言（英问德典）

- **官方**：靠 LLM 生成德语检索 query + BM25（但质量依赖 LLM）。
- **参赛者**：更偏向 **多语言 embedding / instruction prefix**（Qwen3 那份写得很明确）。

### 4) 精排（rerank）

- **官方 baseline**：主要靠 LLM 在对话里“挑 citation”，没有独立 cross-encoder rerank 模块（至少不是主路径）。
- **BGE / Qwen 两条参赛者 notebook**：**CrossEncoder / Qwen reranker** 是核心增益点之一。

### 5) 训练数据怎么用

- **官方 baseline**：主要跑 `val/test` 生成提交；训练集不是这条 notebook 的主线。
- **`agentic-rag-fine-tuned-minilm-2-6m-faiss.ipynb`**：明确用 `train.csv` 做 **hard negative mining + embedding 微调**（这是与官方差异最大的方向之一）。

### 6) 工程产物

- **官方**：偏“可运行比赛 starter + 可解释日志（all_logs）”。
- **`utility-swiss-legal-corpus.ipynb`**：偏 **离线建库**（parquet + 向量），是基础设施而不是提交方案。

---

## 你该把哪条路线当成“官方 baseline 的升级方向”

如果你想在**尽量少改架构**的前提下提升：

1. **优先学**：`qwen3-embedding-reranker-lb-0-065.ipynb` / `llm-agentic-legal-information-retrieval.ipynb`  
   它们最接近“工业检索 + rerank”主战场。
2. **进阶学**：`agentic-rag-fine-tuned-minilm-2-6m-faiss.ipynb`  
   重点学 **RRF + hard negative + 微调 embedding + 大规模索引的工程节奏**。
3. **不建议当主线**：`perfect-score-with-zero-retrieval.ipynb`

---

## 和官方 baseline 的“互补关系”（怎么组合）

一种常见组合思路（不是唯一答案）：

- **保留官方 ReAct** 做 query 规划/改写/多轮策略；
- **把底层检索器**替换成参赛者那种 **hybrid + rerank**（或至少加 rerank）。

这样你同时拿到：

- 官方 notebook 的“可解释 agent 行为”
- 参赛者方案的“召回覆盖 + 精排稳定性”

---

## 相关阅读（本目录）

- `howtodo/utility-swiss-legal-corpus.md`
- `howtodo/qwen3-embedding-reranker-lb-0-065.md`
- `howtodo/llm-agentic-legal-information-retrieval.md`
- `howtodo/lexicross-english-german-swiss-law.md`
- `howtodo/perfect-score-with-zero-retrieval.md`
- `howtodo/agentic-rag-fine-tuned-minilm-2-6m-faiss.md`
