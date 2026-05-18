# agentic-rag-fine-tuned-minilm-2-6m-faiss.ipynb 做了什么

## 这份 notebook 的定位
这是一份**超长实验型 notebook**，从 EDA 到基线到大规模检索到微调都做了，属于“完整研究日志 + 提交流水线”。

## 总体路线图
1. 数据探索（train/val/test/laws/courts）
2. 小规模实验（MiniLM dense、BM25、混合 RRF）
3. 扩展到大规模统一索引（约 2.6M）
4. 发现问题（噪声/长度偏置/误召回）
5. Hard Negative Mining
6. 微调 embedding（sentence-transformers）
7. 重建 FAISS 并重新提交

## 关键技术点
- **跨语言 embedding**：核心是 multilingual MiniLM 路线
- **BM25 + Dense 融合**：用 RRF 做混排
- **FAISS 大索引**：统一检索法条与判例
- **Hard Negative Mining**：
  - 对每个 train query，从检索结果中找“不是 gold 但最像 gold 的负样本”
  - 构建 `(query, positive, negative)` 训练样本
- **微调**
  - 用 `InputExample` + `MultipleNegativesRankingLoss`
  - 通常 1 epoch 做 domain adaptation
- **A/B 验证**
  - 微调前后重建索引对比效果

## 为什么叫 2.6M
- 指的是进入检索池的文档/块规模达到约 260 万级别（统一库），不是模型参数大小。

## 提交阶段做了什么
- 对 test queries 批量推理
- 通过检索 + （某些阶段含生成/重排）得到 citation 列表
- 导出多版本提交文件（如 `submission_finetuned_laws.csv`）

## 优点
- 覆盖面非常全：检索、融合、微调、评估、提交全链路。
- 明确暴露了大规模检索常见坑（噪声、长度偏置、FP 爆炸）。
- 提供了“从 baseline 到迭代优化”的完整方法论。

## 局限
- notebook 过长，工程可维护性差，复用成本高。
- 含大量实验分支，直接照抄容易踩状态依赖问题。
- 运行成本较高（时间/GPU/内存消耗都大）。

## 你最该学的三件事
1. **RRF 混合检索**是稳定提升基础。
2. **Hard Negative Mining + 轻量微调 embedding**很有效。
3. **大规模索引要分阶段验证**，否则容易“看起来更大，分数反而下降”。
