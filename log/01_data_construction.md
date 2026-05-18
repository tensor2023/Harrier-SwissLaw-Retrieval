# Step 2: 数据构造日志
时间: 2026-05-14

## 结果
- 正样本对: 3570
- 找不到citation文本: 1340
- 最终训练记录: 3570
- 每条正样本配 5 个难负样本
- 难负样本策略: BM25 TopK-PercPos (thresh=正样本得分×0.95)
- 输出文件: /home/gaoxueqing/2026/Competitions/LLMSwiss/data/finetune_pairs.jsonl

## 优化说明
- court_considerations 改为流式加载，只读取gold citations需要的行
- laws citation→idx 用dict O(1)查找替代list.index() O(n)
- numpy array 加速 BM25 scores 操作

## 下一步
运行 02_finetune_harrier.py 进行Harrier微调
