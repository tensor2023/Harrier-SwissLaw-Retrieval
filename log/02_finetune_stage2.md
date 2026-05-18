# Harrier微调 Stage 2 日志
时间: 2026-05-14

## 配置
- 基础模型: models/harrier-swiss/stage1
- 阶段: Stage 2 (hard negatives)
- Epochs: 2
- Batch/GPU: 4, 总effective batch: 32
- LR: 2e-06
- Temperature: 0.02
- Max seq len: 512

## 结果
- 训练步数: 448
- 最终avg loss: 1.0728
- 输出路径: /home/gaoxueqing/2026/Competitions/LLMSwiss/models/harrier-swiss/stage2
