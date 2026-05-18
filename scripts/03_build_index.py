"""
Step 4: 用微调后的 Harrier 为 laws_de.csv 建 embedding 索引
输出: data/laws_embeddings.npy, data/laws_citations.json
"""
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

MODEL_PATH = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/models/harrier-swiss/stage2")
DATA_DIR   = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/Omnilex-Agentic-Retrieval-Competition-main/data")
OUT_DIR    = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/data")
LOG_DIR    = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/log")
BATCH_SIZE = 1024
MAX_SEQ    = 512
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

def mean_pool(last_hidden, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    return (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)

@torch.no_grad()
def encode_batch(model, tokenizer, texts):
    enc = tokenizer(texts, padding=True, truncation=True,
                    max_length=MAX_SEQ, return_tensors="pt").to(DEVICE)
    out = model(**enc)
    emb = mean_pool(out.last_hidden_state, enc["attention_mask"])
    return F.normalize(emb, dim=-1).cpu().float().numpy()

print(f"Loading model from {MODEL_PATH}...")
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
model = AutoModel.from_pretrained(str(MODEL_PATH), torch_dtype=torch.bfloat16).to(DEVICE).eval()

print("Loading laws_de.csv...")
laws = pd.read_csv(DATA_DIR / "laws_de.csv")
laws["citation"] = laws["citation"].str.strip()
laws["text"]     = laws["text"].str.strip()
citations = laws["citation"].tolist()
texts     = laws["text"].tolist()
print(f"  {len(texts)} laws loaded")

print(f"Encoding on {DEVICE}...")
all_embs = []
for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Encoding laws"):
    batch = texts[i : i + BATCH_SIZE]
    all_embs.append(encode_batch(model, tokenizer, batch))

embeddings = np.vstack(all_embs)
print(f"Embeddings shape: {embeddings.shape}")

np.save(str(OUT_DIR / "laws_embeddings.npy"), embeddings)
with open(str(OUT_DIR / "laws_citations.json"), "w", encoding="utf-8") as f:
    json.dump(citations, f, ensure_ascii=False)

print(f"Saved → {OUT_DIR}/laws_embeddings.npy + laws_citations.json")

with open(LOG_DIR / "03_build_index.md", "w") as f:
    f.write(f"""# Step 4: Build Embedding Index
时间: 2026-05-15

## 结果
- 模型: {MODEL_PATH}
- 法条数: {len(texts)}
- 向量维度: {embeddings.shape[1]}
- 输出: laws_embeddings.npy ({embeddings.nbytes / 1e6:.1f} MB), laws_citations.json
""")
