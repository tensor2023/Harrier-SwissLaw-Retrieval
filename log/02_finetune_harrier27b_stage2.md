# Harrier-27B LoRA 微调 Stage 2

## 配置
- 基础模型: /mnt/data/gaoxueqing/2026/Competitions/LLMSwiss/models/harrier-27b (4-bit NF4)
- LoRA rank: 64, alpha: 128
- Target: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
- Epochs: 2, eff_batch: 24
- LR: 2e-05, DDP + 4-bit + BF16

## 结果
- 步数: 298, 最终 avg loss: 0.1123
- LoRA → /mnt/data/gaoxueqing/2026/Competitions/LLMSwiss/models/harrier-swiss-lora/stage2
