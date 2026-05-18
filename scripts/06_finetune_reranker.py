"""
Step 6: 微调 BGE-reranker-v2-m3
数据: data/finetune_pairs.jsonl  (query / positive / negatives)
正样本 label=1, 负样本 label=0
全量微调，1 epoch, 约20分钟
"""
import json
import random
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.optim import AdamW
from tqdm import tqdm

# ── 路径 ──────────────────────────────────────────────────────────────────────
BGE_LOCAL  = "/mnt/data/gaoxueqing/.cache/huggingface/hub/models--BAAI--bge-reranker-v2-m3/snapshots/953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
DATA_PATH  = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/data/finetune_pairs.jsonl")
SAVE_PATH  = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/models/bge-reranker-swiss")
LOG_DIR    = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/log")

# ── 超参 ──────────────────────────────────────────────────────────────────────
MAX_LEN    = 512
BATCH_SIZE = 16      # per GPU
LR         = 2e-5
EPOCHS     = 2
NEG_PER    = 3       # negatives per positive to use
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
GPU_IDS    = list(range(min(4, torch.cuda.device_count())))  # use up to 4 GPUs

random.seed(42)

# ── 数据集 ────────────────────────────────────────────────────────────────────
class RerankerDataset(Dataset):
    def __init__(self, jsonl_path, neg_per=NEG_PER):
        self.pairs  = []   # (query, text, label)
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                q   = rec["query"].strip()
                pos = rec["positive"].strip()
                self.pairs.append((q, pos, 1.0))
                negs = rec.get("negatives", [])
                random.shuffle(negs)
                for neg in negs[:neg_per]:
                    self.pairs.append((q, neg.strip(), 0.0))
        random.shuffle(self.pairs)
        print(f"Dataset: {len(self.pairs)} pairs "
              f"({sum(1 for _,_,l in self.pairs if l==1)} pos, "
              f"{sum(1 for _,_,l in self.pairs if l==0)} neg)")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]

def collate_fn(batch):
    queries = [b[0] for b in batch]
    texts   = [b[1] for b in batch]
    labels  = torch.tensor([b[2] for b in batch], dtype=torch.float)
    return queries, texts, labels

# ── 训练 ──────────────────────────────────────────────────────────────────────
print(f"Loading BGE reranker from: {BGE_LOCAL}")
tokenizer = AutoTokenizer.from_pretrained(BGE_LOCAL)
model     = AutoModelForSequenceClassification.from_pretrained(
    BGE_LOCAL, dtype=torch.bfloat16
)

if len(GPU_IDS) > 1:
    print(f"DataParallel on GPUs: {GPU_IDS}")
    model = torch.nn.DataParallel(model, device_ids=GPU_IDS)

model = model.to(DEVICE).train()

dataset    = RerankerDataset(DATA_PATH)
loader     = DataLoader(dataset, batch_size=BATCH_SIZE * max(1, len(GPU_IDS)),
                        shuffle=True, collate_fn=collate_fn, num_workers=4)
optimizer  = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
loss_fn    = torch.nn.BCEWithLogitsLoss()

total_steps = len(loader) * EPOCHS
warmup_steps = total_steps // 10

from transformers import get_linear_schedule_with_warmup
scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

best_loss = float("inf")
for epoch in range(EPOCHS):
    total_loss = 0.0
    for step, (queries, texts, labels) in enumerate(tqdm(loader, desc=f"Epoch {epoch+1}")):
        pairs = [[q, t] for q, t in zip(queries, texts)]
        enc   = tokenizer(pairs, padding=True, truncation=True,
                          max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
        labels = labels.to(DEVICE)

        logits = model(**enc).logits.squeeze(-1)
        loss   = loss_fn(logits.float(), labels)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        if step % 50 == 0:
            print(f"  Step {step}/{len(loader)}  loss={loss.item():.4f}")

    avg = total_loss / len(loader)
    print(f"Epoch {epoch+1} avg loss: {avg:.4f}")
    if avg < best_loss:
        best_loss = avg
        m = model.module if hasattr(model, "module") else model
        SAVE_PATH.mkdir(parents=True, exist_ok=True)
        m.save_pretrained(str(SAVE_PATH))
        tokenizer.save_pretrained(str(SAVE_PATH))
        print(f"  Saved best model → {SAVE_PATH}")

print(f"\nDone. Best loss: {best_loss:.4f}")
with open(LOG_DIR / "06_finetune_reranker.md", "w") as f:
    f.write(f"""# Reranker Finetune Log
- Model: BAAI/bge-reranker-v2-m3 (local)
- Data: {DATA_PATH} ({len(dataset)} pairs)
- Epochs: {EPOCHS}, LR: {LR}, Batch: {BATCH_SIZE * max(1, len(GPU_IDS))}
- Best loss: {best_loss:.4f}
- Saved: {SAVE_PATH}
""")
