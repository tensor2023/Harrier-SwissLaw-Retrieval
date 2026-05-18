# Harrier微调 Stage 1 日志
时间: 2026-05-14

## 配置
- 基础模型: /home/gaoxueqing/2026/Competitions/LLMSwiss/models/harrier-0.6b
- 阶段: Stage 1 (in-batch negatives)
- Epochs: 1
- Batch/GPU: 8, 总effective batch: 64
- LR: 2e-05
- Temperature: 0.02
- Max seq len: 512

## 结果
- 训练步数: 112
- 最终avg loss: 1.3482
- 输出路径: /home/gaoxueqing/2026/Competitions/LLMSwiss/models/harrier-swiss/stage1
