# qwen3-embedding-reranker-lb-0-065.ipynb 做了什么

## 这份 notebook 的定位
这是一个**较完整、可提交**的混合检索方案：`BM25 + Dense(FAISS) + RRF + Qwen3 Reranker`，并且在 `val` 上做了 Macro F1 评估，再对 `test` 产出提交文件。

## 核心思想
- 跨语言检索：英文 query 对德文法条/判例。
- 先用召回扩大候选，再用 reranker 精排，提高 citation 级别命中。

## 数据与模型
- 数据：`train.csv`, `val.csv`, `test.csv`, `laws_de.csv`, `court_considerations.csv`
- Embedding：`Qwen/Qwen3-Embedding-0.6B`
- Reranker：`Qwen/Qwen3-Reranker-0.6B`
- 索引：
  - 法条：BM25 + FAISS（向量）
  - 判例：BM25（因为判例体量太大，notebook 中没有全量向量化）

## 主要流程
1. **配置阶段**
   - 设定 `TOP_K_RETRIEVAL`, `TOP_K_FINAL`, `RRF_K`, `LAWS_EXPANSION_TOP_K` 等超参。
   - 做多 GPU 分工（embedding 与 reranker 分配不同 GPU）。
2. **文本构造**
   - 法条 embedding 文本用 `citation + title + text`，增强精确召回。
3. **召回层**
   - BM25：法条和判例分别建索引。
   - Dense：法条向量编码后建 FAISS `IndexFlatIP`。
4. **融合层（RRF）**
   - 用 Reciprocal Rank Fusion 合并 BM25 和 Dense 的排名。
5. **Query expansion**
   - 用前若干法条 citation 扩展 query，再去检索判例。
6. **候选合并去重**
   - 法条候选 + 判例候选并集。
7. **Rerank**
   - Qwen3 reranker 对候选打分，输出 top-k citations。
8. **验证与提交**
   - 在 `val` 计算 Macro F1。
   - 对 `test` 生成 `submission.csv`。

## 这份方案的优点
- 结构完整：从召回到精排到评估到提交全链路都有。
- 多阶段组合：比单一 BM25 或单一向量检索更稳。
- 工程落地性强：可直接作为你自己的主线 baseline。

## 可能的短板
- 判例未全量 dense 化，可能丢掉部分跨语言语义召回能力。
- reranker 成本较高，推理速度受限于 GPU。
- 超参敏感，需要调 `top_k`、融合策略、截断长度。

## 你可以怎么用
- 直接跑通拿一个可提交基线；
- 然后做三件事迭代：  
  1) 调 `TOP_K_RETRIEVAL / TOP_K_FINAL`  
  2) 优化 query expansion  
  3) 对判例做更强召回（如分块+向量索引）
