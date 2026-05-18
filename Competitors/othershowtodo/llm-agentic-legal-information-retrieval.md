# llm-agentic-legal-information-retrieval.ipynb 做了什么

## 这份 notebook 的定位
这是一个**双 GPU 的混合检索 + rerank 提交脚本**，比上面的 Qwen 版本更偏 BAAI 系列模型组合：
- Embedding：`BAAI/bge-m3`
- Reranker：`BAAI/bge-reranker-v2-m3`

## 关键配置
- 强依赖 2 张 GPU：
  - `cuda:0` 做 embedding 与 dense 检索
  - `cuda:1` 做 reranker
- 检索超参：
  - `top_k_retrieval = 60`
  - `top_k_final = 10`

## 主流程
1. **加载数据**
   - 读取 laws、court、test。
   - 构建合法 citation 集合用于输出过滤。
2. **建索引**
   - BM25（法条和判例都建）
   - Dense embedding（法条做全量编码）
3. **检索器封装（LegalRetriever）**
   - `hybrid_search_laws(query)`：法条 dense + sparse 融合
   - `search_courts(query)`：判例 BM25
   - `rerank(query, candidates)`：cross-encoder 重排
4. **逐 query 预测**
   - 先搜法条
   - 用 top law 做 query 扩展搜判例
   - 合并候选并 rerank
   - 取 top-k，拼成 `predicted_citations`
5. **导出提交**
   - 写出 `submission.csv`

## 与官方 starter 的关系
- 不是 ReAct 那种“LLM 多轮调用工具” agent；
- 更像经典工业检索流水线：**召回 + 融合 + 精排**。

## 优点
- 方法成熟，性能通常比纯生成稳定。
- 双 GPU 并行利用效率较高。
- 结构清晰，便于替换任一模块（embedding/reranker/融合策略）。

## 缺点和风险
- 判例规模太大，dense 只做 laws 时，可能错过部分判例语义召回。
- CrossEncoder rerank 开销大，慢于纯召回方案。
- 如果 GPU 不足，会明显变慢或跑不动。

## 你可以如何改进
- 把判例也做分块向量索引（至少对热点子集）。
- 用 RRF 或学习型融合替代简单 rank 融合。
- 对输出做 citation 规范化与阈值控制（降低 false positives）。
