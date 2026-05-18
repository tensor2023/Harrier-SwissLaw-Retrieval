"""
Step 2: 微调 Harrier-27B (Embedding Domain Adaptation)
两阶段训练:
  Stage 1 - in-batch negatives (热身, 1 epoch)
  Stage 2 - hard negatives (精调, 2 epochs)

策略: 4-bit NF4 量化 + LoRA → DDP 多卡同步
(避免 FSDP/ZeRO-3 分布式分片带来的内存管理问题)

用法:
  torchrun --nproc_per_node=8 02_finetune_harrier.py --stage 1
  torchrun --nproc_per_node=8 02_finetune_harrier.py --stage 2
"""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model

os.environ["TORCH_NCCL_AVOID_RECORD_STREAMS"] = "1"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ── 配置 ─────────────────────────────────────────────────────────────────────
MODEL_NAME    = "/mnt/data/gaoxueqing/2026/Competitions/LLMSwiss/models/harrier-27b"
DATA_PATH     = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/data/finetune_pairs.jsonl")
OUT_DIR       = Path("/mnt/data/gaoxueqing/2026/Competitions/LLMSwiss/models/harrier-swiss-lora")
LOG_DIR       = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/log")
MAX_SEQ_LEN   = 512
BATCH_SIZE    = 8        # per GPU; 8 GPUs + GRAD_ACCUM=2 → effective 128
GRAD_ACCUM    = 2
LR_STAGE1     = 2e-4
LR_STAGE2     = 2e-5
TEMP          = 0.02
HARD_NEG_K    = 3
LORA_R        = 64
LORA_ALPHA    = 128


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", type=int, default=1, choices=[1, 2])
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--resume", type=str, default=None,
                   help="Path to checkpoint dir to resume from")
    return p.parse_args()


# ── Dataset ──────────────────────────────────────────────────────────────────
class RetrievalDataset(Dataset):
    def __init__(self, path: Path, stage: int):
        self.records = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                self.records.append(json.loads(line))
        self.stage = stage

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        item = {"query": r["query"], "positive": r["positive"]}
        if self.stage == 2 and r.get("negatives"):
            negs = r["negatives"][:HARD_NEG_K]
            item["negatives"] = negs
        return item


def collate_fn(batch):
    queries   = [b["query"]    for b in batch]
    positives = [b["positive"] for b in batch]
    negatives = []
    for b in batch:
        if "negatives" in b:
            negatives.extend(b["negatives"])
    return queries, positives, negatives


# ── 模型与嵌入 ────────────────────────────────────────────────────────────────
def mean_pool(last_hidden, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    return (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


def build_model_and_tokenizer(device_id: int):
    """4-bit 量化加载 + LoRA (每张卡独立的完整副本)。"""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModel.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map={"": device_id},  # 单卡加载
        low_cpu_mem_usage=True,
    )
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]
    lora_config = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA,
        target_modules=target_modules,
        lora_dropout=0.05, bias="none", task_type=None,
    )
    model = get_peft_model(model, lora_config)
    # 确保 LoRA 参数为 BF16
    for param in model.parameters():
        if param.requires_grad and param.data.dtype != torch.bfloat16:
            param.data = param.data.to(torch.bfloat16)
    model.print_trainable_parameters()
    return model, tokenizer


# ── InfoNCE loss ──────────────────────────────────────────────────────────────
def infonce_loss(q_emb, p_emb, n_emb=None, temp=TEMP):
    sim = torch.matmul(q_emb, p_emb.T) / temp
    labels = torch.arange(len(q_emb), device=q_emb.device)
    if n_emb is not None and len(n_emb) > 0:
        n_sim = torch.matmul(q_emb, n_emb.T) / temp
        sim = torch.cat([sim, n_sim], dim=1)
    return F.cross_entropy(sim, labels)


# ── Checkpoint functions ───────────────────────────────────────────────────────
def save_checkpoint(model, optimizer, scheduler, global_step, epoch_num, ckpt_dir):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # LoRA weights
    lora_sd = {k: v.cpu() for k, v in model.module.state_dict().items()
               if ".lora_" in k or k.endswith(".scaling")}
    torch.save(lora_sd, ckpt_dir / "lora_weights.pt")
    # Optimizer
    torch.save(optimizer.state_dict(), ckpt_dir / "optimizer.pt")
    # Training state
    torch.save({"global_step": global_step, "epoch": epoch_num,
                "scheduler_lr": scheduler.get_last_lr()},
               ckpt_dir / "training_state.pt")

def load_checkpoint(model, optimizer, ckpt_dir, device_id):
    lora_sd = torch.load(ckpt_dir / "lora_weights.pt", map_location="cpu")
    model.module.load_state_dict(lora_sd, strict=False)
    opt_sd = torch.load(ckpt_dir / "optimizer.pt", map_location=f"cuda:{device_id}")
    optimizer.load_state_dict(opt_sd)
    state = torch.load(ckpt_dir / "training_state.pt", map_location="cpu")
    return state["global_step"], state["epoch"]

# ── 训练 ──────────────────────────────────────────────────────────────────────
def train(args):
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    torch.cuda.set_device(rank)

    def log(msg):
        if rank == 0:
            print(msg, flush=True)

    log(f"[Rank {rank}/{world_size}] Loading 4-bit model on GPU {rank}...")
    model, tokenizer = build_model_and_tokenizer(rank)

    # DDP 包装
    model = DDP(model, device_ids=[rank], find_unused_parameters=False)
    log("DDP wrapping done.")

    lr = LR_STAGE1 if args.stage == 1 else LR_STAGE2
    epochs = args.epochs or (1 if args.stage == 1 else 2)
    per_gpu_batch = args.batch_size or BATCH_SIZE

    # 数据
    dataset = RetrievalDataset(DATA_PATH, stage=args.stage)
    sampler = DistributedSampler(dataset, shuffle=True)
    dataloader = DataLoader(
        dataset, batch_size=per_gpu_batch, sampler=sampler,
        collate_fn=collate_fn, num_workers=4, pin_memory=True,
    )

    params = [p for p in model.parameters() if p.requires_grad]
    log(f"Trainable params: {sum(p.numel() for p in params):,}")
    optimizer = AdamW(params, lr=lr, weight_decay=0.01)

    total_steps = max(1, (len(dataset) // (per_gpu_batch * world_size * GRAD_ACCUM)) * epochs)
    warmup_steps = max(1, total_steps // 10)
    warmup = LinearLR(optimizer, start_factor=0.1, total_iters=warmup_steps)
    cosine = CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps)
    scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[warmup_steps])

    log(f"Stage {args.stage}: {len(dataset)} samples × {epochs} epochs, "
        f"eff_batch={per_gpu_batch * world_size * GRAD_ACCUM}, ~{total_steps} steps")

    # ── Resume from checkpoint ────────────────────────────────────────────────
    start_epoch = 0
    global_step = 0
    if args.resume:
        ckpt_path = Path(args.resume)
        if rank == 0:
            log(f"Resuming from checkpoint: {ckpt_path}")
        gs, ep = load_checkpoint(model, optimizer, ckpt_path, rank)
        global_step = gs
        start_epoch = ep + 1  # next epoch after saved one
        if rank == 0:
            log(f"  → loaded: global_step={global_step}, start_epoch={start_epoch}")

    # ── 训练循环 ────────────────────────────────────────────────────────────
    model.train()
    optimizer.zero_grad()

    for epoch in range(start_epoch, epochs):
        sampler.set_epoch(epoch)
        total_loss = 0.0

        for batch_idx, (queries, positives, negatives) in enumerate(dataloader):
            def encode(texts):
                enc = tokenizer(texts, padding=True, truncation=True,
                                max_length=MAX_SEQ_LEN, return_tensors="pt")
                out = model(input_ids=enc["input_ids"].to(rank),
                            attention_mask=enc["attention_mask"].to(rank))
                emb = mean_pool(out.last_hidden_state,
                                enc["attention_mask"].to(rank))
                return F.normalize(emb, dim=-1)

            q_emb = encode(queries)
            p_emb = encode(positives)
            n_emb = encode(negatives) if negatives else None

            raw_loss = infonce_loss(q_emb, p_emb, n_emb)
            loss = raw_loss / GRAD_ACCUM
            loss.backward()
            total_loss += raw_loss.item()

            if (batch_idx + 1) % GRAD_ACCUM == 0:
                for p in params:
                    if p.grad is not None:
                        p.grad.data = torch.nan_to_num_(p.grad.data)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 5 == 0 and rank == 0:
                    avg = total_loss / max(1, global_step)
                    log(f"  step={global_step} loss={avg:.4f} "
                        f"lr={scheduler.get_last_lr()[0]:.2e}")

        if rank == 0:
            log(f"Epoch {epoch+1} avg loss: {total_loss/max(1,global_step):.4f}")
            # Save checkpoint after each epoch
            ckpt_dir = OUT_DIR / f"stage{args.stage}" / "ckpt"
            save_checkpoint(model, optimizer, scheduler, global_step, epoch, ckpt_dir)
            log(f"Checkpoint saved → {ckpt_dir} (step={global_step})")

    # ── 保存 LoRA ────────────────────────────────────────────────────────────
    if rank == 0:
        out_path = OUT_DIR / f"stage{args.stage}"
        out_path.mkdir(parents=True, exist_ok=True)

        lora_sd = {}
        for k, v in model.module.state_dict().items():
            if ".lora_" in k or k.endswith(".scaling"):
                lora_sd[k] = v.cpu()

        try:
            from safetensors.torch import save_file as st_save
            st_save(lora_sd, out_path / "adapter_model.safetensors",
                    metadata={"format": "pt"})
        except ImportError:
            torch.save(lora_sd, out_path / "adapter_model.bin")

        adapter_config = {
            "adapter_type": "LORA",
            "base_model_name_or_path": MODEL_NAME,
            "bias": "none", "fan_in_fan_out": False,
            "inference_mode": True,
            "lora_alpha": LORA_ALPHA, "lora_dropout": 0.05,
            "modules_to_save": None, "peft_type": "LORA",
            "r": LORA_R, "revision": None,
            "target_modules": [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            "task_type": None,
        }
        with open(out_path / "adapter_config.json", "w") as f:
            json.dump(adapter_config, f, indent=2)

        tokenizer.save_pretrained(str(out_path))

        avg_loss = total_loss / max(1, global_step)
        log(f"LoRA ({len(lora_sd)} keys) saved → {out_path}")

        # 日志
        log_path = LOG_DIR / f"02_finetune_harrier27b_stage{args.stage}.md"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w") as f:
            f.write(f"""# Harrier-27B LoRA 微调 Stage {args.stage}

## 配置
- 基础模型: {MODEL_NAME} (4-bit NF4)
- LoRA rank: {LORA_R}, alpha: {LORA_ALPHA}
- Target: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
- Epochs: {epochs}, eff_batch: {per_gpu_batch * world_size * GRAD_ACCUM}
- LR: {lr}, DDP + 4-bit + BF16

## 结果
- 步数: {global_step}, 最终 avg loss: {avg_loss:.4f}
- LoRA → {out_path}
""")
        log(f"Log saved → {log_path}")

    dist.destroy_process_group()


if __name__ == "__main__":
    args = parse_args()
    train(args)
