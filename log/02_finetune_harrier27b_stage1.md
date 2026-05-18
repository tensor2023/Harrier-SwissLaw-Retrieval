# Harrier-27B LoRA 微调 Stage 1

## 配置
- 基础模型: /mnt/data/gaoxueqing/2026/Competitions/LLMSwiss/models/harrier-27b (4-bit NF4)
- LoRA rank: 64, alpha: 128
- Target: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
- Epochs: 1, eff_batch: 48
- LR: 0.0002, DDP + 4-bit + BF16

## 结果
- 步数: 74, 最终 avg loss: 0.9623
- LoRA → /mnt/data/gaoxueqing/2026/Competitions/LLMSwiss/models/harrier-swiss-lora/stage1
