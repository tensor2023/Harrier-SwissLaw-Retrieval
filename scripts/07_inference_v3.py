"""
推理 v3: laws+court RRF → BGE reranker精排 → 动态截断
主要改进:
  1. BGE-reranker-v2-m3 交叉编码器精排（多语言，EN query vs DE text）
  2. 优先使用微调后的reranker，fallback到预训练
  3. 动态截断：基于相邻得分gap决定输出数量
"""
import json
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
HARRIER_PATH    = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/models/harrier-swiss/stage2")
BGE_FINETUNED   = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/models/bge-reranker-swiss")
BGE_PRETRAINED  = "/mnt/data/gaoxueqing/.cache/huggingface/hub/models--BAAI--bge-reranker-v2-m3/snapshots/953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
DATA_DIR        = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/Omnilex-Agentic-Retrieval-Competition-main/data")
INDEX_DIR       = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/data")
LOG_DIR         = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/log")
DEVICE          = "cuda" if torch.cuda.is_available() else "cpu"

# ── 超参 ──────────────────────────────────────────────────────────────────────
DENSE_TOPK   = 100
SPARSE_TOPK  = 100
COURT_TOPK   = 100
RRF_K        = 60
RERANK_TOPK  = 60    # 送入reranker的候选数
MIN_PRED     = 1
MAX_PRED     = 20
GAP_THRESH   = 0.08  # 相邻得分差超过此值则截断

# ── 工具函数 ──────────────────────────────────────────────────────────────────
def mean_pool(last_hidden, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    return (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)

@torch.no_grad()
def encode(model, tokenizer, texts, max_len=512):
    enc = tokenizer(texts, padding=True, truncation=True,
                    max_length=max_len, return_tensors="pt").to(DEVICE)
    out = model(**enc)
    emb = mean_pool(out.last_hidden_state, enc["attention_mask"])
    return F.normalize(emb, dim=-1).float()

def rrf(rankings, k=RRF_K):
    scores = {}
    for ranked in rankings:
        for rank, doc in enumerate(ranked):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)

@torch.no_grad()
def rerank(r_model, r_tok, query, texts, batch_size=16):
    """Cross-encoder reranking, returns float list len==len(texts)"""
    all_scores = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        pairs = [[query, t] for t in batch_texts]
        enc   = r_tok(pairs, padding=True, truncation=True,
                      max_length=512, return_tensors="pt").to(DEVICE)
        logits = r_model(**enc).logits.squeeze(-1)
        all_scores.extend(torch.sigmoid(logits.float()).cpu().tolist())
    return all_scores

def dynamic_threshold(scores):
    """在最大gap处截断，保证 [MIN_PRED, MAX_PRED]"""
    n = len(scores)
    if n <= MIN_PRED:
        return n
    best_cut = MAX_PRED
    for i in range(MIN_PRED, min(n, MAX_PRED)):
        gap = scores[i - 1] - scores[i]
        if gap >= GAP_THRESH:
            best_cut = i
            break
    return best_cut

# ── 1. 法条索引 ───────────────────────────────────────────────────────────────
print("Loading laws index...")
law_emb = torch.from_numpy(
    np.load(str(INDEX_DIR / "laws_embeddings.npy"))
).to(DEVICE)
with open(INDEX_DIR / "laws_citations.json", encoding="utf-8") as f:
    law_cits = json.load(f)
laws_df   = pd.read_csv(DATA_DIR / "laws_de.csv")
law_texts = laws_df["text"].str.strip().tolist()
print(f"  {law_emb.shape[0]} laws, dim={law_emb.shape[1]}")

# ── 2. laws TF-IDF ───────────────────────────────────────────────────────────
print("Building laws TF-IDF...")
law_tfidf = TfidfVectorizer(max_features=50000, sublinear_tf=True,
                             analyzer="word", token_pattern=r"\S+")
law_mat = normalize(law_tfidf.fit_transform(law_texts), norm="l2")

# ── 3. court TF-IDF ──────────────────────────────────────────────────────────
print("Loading court_considerations...")
court_cits_list  = []
court_texts_list = []
for chunk in tqdm(
    pd.read_csv(DATA_DIR / "court_considerations.csv",
                usecols=["citation", "text"], chunksize=100_000),
    desc="Loading court", total=25
):
    chunk = chunk.dropna(subset=["text"])
    court_cits_list.extend(chunk["citation"].str.strip().tolist())
    court_texts_list.extend(chunk["text"].str.strip().tolist())

print(f"  {len(court_cits_list)} court docs")
print("Building court TF-IDF...")
court_tfidf = TfidfVectorizer(max_features=100000, sublinear_tf=True,
                               analyzer="word", token_pattern=r"\S+")
court_mat = normalize(court_tfidf.fit_transform(court_texts_list), norm="l2")

# ── 4. Harrier 编码器 ─────────────────────────────────────────────────────────
print("Loading Harrier...")
h_tok = AutoTokenizer.from_pretrained(str(HARRIER_PATH))
h_mod = AutoModel.from_pretrained(str(HARRIER_PATH),
                                   dtype=torch.bfloat16).to(DEVICE).eval()

# ── 5. BGE Reranker ───────────────────────────────────────────────────────────
if BGE_FINETUNED.exists():
    bge_path = str(BGE_FINETUNED)
    print(f"Loading finetuned BGE reranker: {bge_path}")
else:
    bge_path = BGE_PRETRAINED
    print(f"Finetuned not found, using pretrained: {bge_path}")

r_tok = AutoTokenizer.from_pretrained(bge_path)
r_mod = AutoModelForSequenceClassification.from_pretrained(
    bge_path, dtype=torch.bfloat16
).to(DEVICE).eval()
print("  BGE reranker loaded")

# ── 6. 推理 ───────────────────────────────────────────────────────────────────
test   = pd.read_csv(DATA_DIR / "test.csv")
preds  = []
n_pred = []

for _, row in tqdm(test.iterrows(), total=len(test), desc="Inference"):
    query = row["query"]

    # Dense (laws)
    q_emb     = encode(h_mod, h_tok, [query])
    sims      = (q_emb @ law_emb.T).squeeze(0)
    dense_top = sims.topk(DENSE_TOPK).indices.cpu().tolist()
    dense_tagged = [("law", i) for i in dense_top]

    # Sparse laws
    q_law_vec   = normalize(law_tfidf.transform([query]), norm="l2")
    law_scores  = (q_law_vec @ law_mat.T).toarray().squeeze(0)
    law_sparse  = law_scores.argsort()[::-1][:SPARSE_TOPK].tolist()
    law_sparse_tagged = [("law", i) for i in law_sparse]

    # Sparse court
    q_court_vec  = normalize(court_tfidf.transform([query]), norm="l2")
    court_scores = (q_court_vec @ court_mat.T).toarray().squeeze(0)
    court_sparse = court_scores.argsort()[::-1][:COURT_TOPK].tolist()
    court_sparse_tagged = [("court", i) for i in court_sparse]

    # RRF
    tag_scores = {}
    for rankings in [dense_tagged, law_sparse_tagged, court_sparse_tagged]:
        for rank, doc in enumerate(rankings):
            tag_scores[doc] = tag_scores.get(doc, 0.0) + 1.0 / (RRF_K + rank + 1)
    fused = sorted(tag_scores, key=tag_scores.get, reverse=True)[:RERANK_TOPK]

    # 取文本
    cand_texts = []
    cand_cits  = []
    for (typ, idx) in fused:
        if typ == "law":
            cand_texts.append(law_texts[idx])
            cand_cits.append(law_cits[idx])
        else:
            cand_texts.append(court_texts_list[idx])
            cand_cits.append(court_cits_list[idx])

    # BGE rerank
    r_scores = rerank(r_mod, r_tok, query, cand_texts)

    # 按reranker得分排序
    scored = sorted(zip(cand_cits, r_scores), key=lambda x: x[1], reverse=True)
    sorted_cits   = [c for c, _ in scored]
    sorted_scores = [s for _, s in scored]

    # 动态截断
    k = dynamic_threshold(sorted_scores)
    selected = sorted_cits[:k]
    n_pred.append(k)
    preds.append(";".join(selected))

# ── 7. 保存 ───────────────────────────────────────────────────────────────────
sub = pd.DataFrame({"query_id": test["query_id"], "predicted_citations": preds})
out = INDEX_DIR / "submission_v3.csv"
sub.to_csv(str(out), index=False)
print(f"\nSaved → {out}")
print(sub.head())

avg_k = sum(n_pred) / len(n_pred)
print(f"Avg citations/query: {avg_k:.1f}  (min={min(n_pred)}, max={max(n_pred)})")

with open(LOG_DIR / "07_inference_v3.md", "w") as f:
    f.write(f"""# Inference v3 Log
- Harrier: {HARRIER_PATH}
- BGE reranker: {bge_path}
- Dense topK: {DENSE_TOPK}, Laws sparse: {SPARSE_TOPK}, Court sparse: {COURT_TOPK}
- Rerank topK: {RERANK_TOPK}, Gap thresh: {GAP_THRESH}
- Avg pred: {avg_k:.1f}, min={min(n_pred)}, max={max(n_pred)}
- Output: {out}
""")
