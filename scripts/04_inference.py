"""
Step 5: 混合检索推理 + 重排序 → submission.csv
流程: Harrier dense (exact GPU) + BM25 sparse → RRF → BGE cross-encoder rerank → threshold
"""
import json
import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from tqdm import tqdm

# ── 路径 ──────────────────────────────────────────────────────────────────────
HARRIER_PATH  = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/models/harrier-swiss/stage2")
RERANKER_NAME = "BAAI/bge-reranker-v2-m3"
DATA_DIR      = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/Omnilex-Agentic-Retrieval-Competition-main/data")
INDEX_DIR     = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/data")
LOG_DIR       = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/log")
OUT_CSV       = INDEX_DIR / "submission.csv"
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"

# ── 超参 ──────────────────────────────────────────────────────────────────────
DENSE_TOPK    = 100   # dense candidate pool
BM25_TOPK     = 100   # sparse candidate pool
RRF_K         = 60    # RRF constant
RERANK_TOPK   = 50    # pass to reranker
SCORE_THRESH  = 0.3   # reranker sigmoid score threshold
MAX_PRED      = 15    # max citations per query
MIN_PRED      = 1

# ── 工具函数 ──────────────────────────────────────────────────────────────────
def mean_pool(last_hidden, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    return (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)

@torch.no_grad()
def encode_queries(model, tokenizer, texts, max_len=512):
    enc = tokenizer(texts, padding=True, truncation=True,
                    max_length=max_len, return_tensors="pt").to(DEVICE)
    out = model(**enc)
    emb = mean_pool(out.last_hidden_state, enc["attention_mask"])
    return F.normalize(emb, dim=-1).float()

def rrf_fuse(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """Reciprocal Rank Fusion over multiple ranked lists of doc indices."""
    scores: dict[int, float] = {}
    for ranked in rankings:
        for rank, doc_id in enumerate(ranked):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)

# ── 1. 加载 dense 索引 ────────────────────────────────────────────────────────
print("Loading embedding index...")
embeddings = torch.from_numpy(
    np.load(str(INDEX_DIR / "laws_embeddings.npy"))
).to(DEVICE)                                          # [N, D]
with open(INDEX_DIR / "laws_citations.json", encoding="utf-8") as f:
    citations = json.load(f)
laws_texts_raw = pd.read_csv(DATA_DIR / "laws_de.csv")["text"].str.strip().tolist()
print(f"  {embeddings.shape[0]} docs, dim={embeddings.shape[1]}")

# ── 2. 加载 Harrier 查询编码器 ────────────────────────────────────────────────
print("Loading Harrier query encoder...")
h_tok = AutoTokenizer.from_pretrained(str(HARRIER_PATH))
h_mod = AutoModel.from_pretrained(str(HARRIER_PATH),
                                  torch_dtype=torch.bfloat16).to(DEVICE).eval()

# ── 3. 建 BM25/TF-IDF 稀疏索引 ───────────────────────────────────────────────
print("Building TF-IDF sparse index...")
tfidf = TfidfVectorizer(max_features=50000, sublinear_tf=True,
                        analyzer="word", token_pattern=r"\S+")
laws_matrix = normalize(tfidf.fit_transform(laws_texts_raw), norm="l2")
print(f"  TF-IDF matrix: {laws_matrix.shape}")

# ── 4. 加载 BGE reranker ──────────────────────────────────────────────────────
print(f"Loading reranker: {RERANKER_NAME}...")
hf_token = os.environ.get("HF_TOKEN")
r_tok = AutoTokenizer.from_pretrained(RERANKER_NAME, token=hf_token)
r_mod = AutoModelForSequenceClassification.from_pretrained(
    RERANKER_NAME, torch_dtype=torch.bfloat16, token=hf_token
).to(DEVICE).eval()
print("  Reranker loaded")

# ── 5. 加载测试集 ─────────────────────────────────────────────────────────────
test = pd.read_csv(DATA_DIR / "test.csv")
queries = test["query"].tolist()
query_ids = test["query_id"].tolist()
print(f"Test queries: {len(queries)}")

# ── 6. 推理 ───────────────────────────────────────────────────────────────────
predictions = []

for qid, query in tqdm(zip(query_ids, queries), total=len(queries), desc="Inference"):

    # Dense retrieval
    q_emb = encode_queries(h_mod, h_tok, [query])          # [1, D]
    sims  = (q_emb @ embeddings.T).squeeze(0)              # [N]
    dense_top = sims.topk(DENSE_TOPK).indices.cpu().tolist()

    # Sparse retrieval (TF-IDF)
    q_vec  = normalize(tfidf.transform([query]), norm="l2")
    sparse_scores = (q_vec @ laws_matrix.T).toarray().squeeze(0)
    sparse_top = sparse_scores.argsort()[::-1][:BM25_TOPK].tolist()

    # RRF fusion
    fused = rrf_fuse([dense_top, sparse_top])[:RERANK_TOPK]

    # Cross-encoder reranking
    pairs = [[query, laws_texts_raw[i]] for i in fused]
    r_scores = []
    batch_size = 16
    for i in range(0, len(pairs), batch_size):
        batch = pairs[i : i + batch_size]
        enc = r_tok(batch, padding=True, truncation=True,
                    max_length=512, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            logits = r_mod(**enc).logits.squeeze(-1)
        r_scores.extend(torch.sigmoid(logits).cpu().tolist())

    # Threshold + sort
    scored = sorted(zip(fused, r_scores), key=lambda x: x[1], reverse=True)
    selected = [citations[idx] for idx, score in scored
                if score >= SCORE_THRESH][:MAX_PRED]
    if len(selected) < MIN_PRED:
        selected = [citations[scored[0][0]]]

    predictions.append(";".join(selected))

# ── 7. 保存 ───────────────────────────────────────────────────────────────────
sub = pd.DataFrame({"query_id": query_ids, "predicted_citations": predictions})
sub.to_csv(str(OUT_CSV), index=False)
print(f"\nSaved submission → {OUT_CSV}")
print(sub.head())

with open(LOG_DIR / "04_inference.md", "w") as f:
    f.write(f"""# Step 5: Inference Log
时间: 2026-05-15

## 配置
- Dense model: {HARRIER_PATH}
- Reranker: {RERANKER_NAME}
- Dense topK: {DENSE_TOPK}, BM25 topK: {BM25_TOPK}
- RRF K: {RRF_K}, Rerank topK: {RERANK_TOPK}
- Score threshold: {SCORE_THRESH}, Max pred: {MAX_PRED}

## 结果
- 预测查询数: {len(predictions)}
- 平均预测citation数: {sum(len(p.split(";")) for p in predictions) / len(predictions):.2f}
- 输出: {OUT_CSV}
""")
