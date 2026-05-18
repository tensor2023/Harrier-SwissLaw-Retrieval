"""
Step 2: 构造Harrier微调训练数据
输出: /home/gaoxueqing/2026/Competitions/LLMSwiss/data/finetune_pairs.jsonl
格式: {"query": str, "positive": str, "negatives": [str, ...]}

优化：
- BM25 get_scores 用 numpy 批量，避免纯Python循环
- citation→idx 用 dict 而非 list.index()，O(1) 查找
- court_considerations 用 chunksize 流式加载，节省内存
"""

import pandas as pd
import numpy as np
import json
import random
import sys
from pathlib import Path
from tqdm import tqdm
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

DATA_DIR = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/Omnilex-Agentic-Retrieval-Competition-main/data")
OUT_DIR  = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/data")
LOG_DIR  = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/log")
OUT_DIR.mkdir(exist_ok=True)

HARD_NEG_PER_POS = 5
TFIDF_TOPK       = 50
PERC_POS_THRESH  = 0.95

random.seed(42)

def log(msg):
    print(msg, flush=True)

# ── 1. 加载 laws + train/val ──────────────────────────────────────────────────
log("Loading laws_de.csv...")
laws  = pd.read_csv(DATA_DIR / "laws_de.csv")
laws["citation"] = laws["citation"].str.strip()
laws["text"]     = laws["text"].str.strip()
laws_map         = dict(zip(laws["citation"], laws["text"]))
laws_texts       = laws["text"].tolist()
laws_citations   = laws["citation"].tolist()
laws_cit_idx     = {c: i for i, c in enumerate(laws_citations)}  # O(1) lookup
log(f"  Laws: {len(laws_map)} entries")

log("Loading train.csv + val.csv...")
train = pd.read_csv(DATA_DIR / "train.csv")
val   = pd.read_csv(DATA_DIR / "val.csv")

# ── 2. 流式加载 court_considerations，只保留 gold citations 的文本 ────────────
log("Collecting gold citations needed from court...")
all_df   = pd.concat([train, val], ignore_index=True)
gold_set = set()
for row in all_df["gold_citations"]:
    for c in str(row).split(";"):
        c = c.strip()
        if c and c not in laws_map:
            gold_set.add(c)
log(f"  Need {len(gold_set)} court citations")

log("Streaming court_considerations.csv (2.4M rows)...")
court_map = {}
chunk_size = 100_000
for chunk in tqdm(
    pd.read_csv(DATA_DIR / "court_considerations.csv",
                usecols=["citation", "text"], chunksize=chunk_size),
    desc="court chunks", total=25
):
    chunk["citation"] = chunk["citation"].str.strip()
    for _, row in chunk[chunk["citation"].isin(gold_set)].iterrows():
        court_map[row["citation"]] = str(row["text"]).strip()
    if len(court_map) == len(gold_set):
        log(f"  All court citations found, stopping early")
        break
log(f"  Found {len(court_map)}/{len(gold_set)} court citations")

def lookup(citation: str):
    c = citation.strip()
    return laws_map.get(c) or court_map.get(c)

# ── 3. 正样本对 ───────────────────────────────────────────────────────────────
log("Building positive pairs...")
positive_pairs = []
missing = 0
for _, row in all_df.iterrows():
    query = str(row["query"]).strip()
    for cit in str(row["gold_citations"]).split(";"):
        text = lookup(cit)
        if text:
            positive_pairs.append((query, text, cit.strip()))
        else:
            missing += 1
log(f"  Positive pairs: {len(positive_pairs)}, missing: {missing}")

# ── 4. TF-IDF 批量硬负样本挖掘（sklearn，全批量矩阵运算）────────────────────
log("Building TF-IDF index on laws (sklearn)...")
vectorizer = TfidfVectorizer(max_features=50000, sublinear_tf=True,
                             analyzer="word", token_pattern=r"\S+")
laws_matrix = vectorizer.fit_transform(laws_texts)   # [175K, 50K] sparse
laws_matrix_norm = normalize(laws_matrix, norm="l2") # 归一化，cos相似度
log(f"  TF-IDF matrix: {laws_matrix_norm.shape}, nnz={laws_matrix_norm.nnz}")

log("Mining hard negatives (batch TF-IDF, TopK-PercPos)...")
queries_text = [q for q, _, _ in positive_pairs]
pos_cits     = [c for _, _, c in positive_pairs]

# 一次性将所有query向量化并计算相似度矩阵 [N_pairs, N_laws]
log("  Vectorizing queries...")
q_matrix = vectorizer.transform(queries_text)
q_matrix_norm = normalize(q_matrix, norm="l2")

log("  Computing similarity matrix (batch)...")
sim_matrix = (q_matrix_norm @ laws_matrix_norm.T).toarray()  # [N_pairs, 175K]
log(f"  Similarity matrix shape: {sim_matrix.shape}")

records = []
for i, (query, pos_text, pos_cit) in enumerate(tqdm(positive_pairs, desc="Hard neg mining")):
    scores   = sim_matrix[i]                                 # [175K]
    pos_idx  = laws_cit_idx.get(pos_cit, -1)
    pos_score = float(scores[pos_idx]) if pos_idx >= 0 else float(np.median(scores[scores > 0]))
    thresh   = pos_score * PERC_POS_THRESH

    top_idx  = scores.argsort()[::-1][:TFIDF_TOPK]
    hard_negs = []
    for idx in top_idx:
        if laws_citations[idx] == pos_cit:
            continue
        if scores[idx] < thresh:
            hard_negs.append(laws_texts[idx])
        if len(hard_negs) >= HARD_NEG_PER_POS:
            break
    while len(hard_negs) < HARD_NEG_PER_POS:
        hard_negs.append(laws_texts[random.randint(0, len(laws_texts) - 1)])

    records.append({"query": query, "positive": pos_text, "negatives": hard_negs})

# ── 6. 保存 ───────────────────────────────────────────────────────────────────
out_path = OUT_DIR / "finetune_pairs.jsonl"
with open(out_path, "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
log(f"Saved {len(records)} pairs → {out_path}")

with open(LOG_DIR / "01_data_construction.md", "w") as f:
    f.write(f"""# Step 2: 数据构造日志
时间: 2026-05-14

## 结果
- 正样本对: {len(positive_pairs)}
- 找不到citation文本: {missing}
- 最终训练记录: {len(records)}
- 每条正样本配 {HARD_NEG_PER_POS} 个难负样本
- 难负样本策略: BM25 TopK-PercPos (thresh=正样本得分×{PERC_POS_THRESH})
- 输出文件: {out_path}

## 优化说明
- court_considerations 改为流式加载，只读取gold citations需要的行
- laws citation→idx 用dict O(1)查找替代list.index() O(n)
- numpy array 加速 BM25 scores 操作

## 下一步
运行 02_finetune_harrier.py 进行Harrier微调
""")
log("Done. Log written.")
