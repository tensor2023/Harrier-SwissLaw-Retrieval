"""
推理 v2: laws (dense+sparse) + court (sparse) → RRF → 多citation预测
关键改进:
  1. 同时检索 court_considerations.csv (2.4M BGE判决文)
  2. FINAL_K 增大到20
  3. 三路RRF融合
"""
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pathlib import Path
from transformers import AutoTokenizer, AutoModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from tqdm import tqdm

HARRIER_PATH = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/models/harrier-swiss/stage2")
DATA_DIR     = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/Omnilex-Agentic-Retrieval-Competition-main/data")
INDEX_DIR    = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/data")
LOG_DIR      = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/log")
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

DENSE_TOPK   = 100
SPARSE_TOPK  = 100
COURT_TOPK   = 100
RRF_K        = 60
FINAL_K      = 20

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
        for rank, doc_id in enumerate(ranked):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)

# ── 1. laws 索引 ──────────────────────────────────────────────────────────────
print("Loading laws index...")
law_emb = torch.from_numpy(
    np.load(str(INDEX_DIR / "laws_embeddings.npy"))
).to(DEVICE)
with open(INDEX_DIR / "laws_citations.json", encoding="utf-8") as f:
    law_cits = json.load(f)
laws_df  = pd.read_csv(DATA_DIR / "laws_de.csv")
law_texts = laws_df["text"].str.strip().tolist()
print(f"  {law_emb.shape[0]} laws")

# ── 2. laws TF-IDF ───────────────────────────────────────────────────────────
print("Building laws TF-IDF...")
law_tfidf = TfidfVectorizer(max_features=50000, sublinear_tf=True,
                             analyzer="word", token_pattern=r"\S+")
law_mat = normalize(law_tfidf.fit_transform(law_texts), norm="l2")

# ── 3. court TF-IDF (流式加载) ────────────────────────────────────────────────
print("Loading court_considerations for TF-IDF (streaming)...")
court_cits_list = []
court_texts_list = []
chunk_size = 100_000
for chunk in tqdm(
    pd.read_csv(DATA_DIR / "court_considerations.csv",
                usecols=["citation", "text"], chunksize=chunk_size),
    desc="Loading court", total=25
):
    chunk = chunk.dropna(subset=["text"])
    chunk["citation"] = chunk["citation"].str.strip()
    chunk["text"]     = chunk["text"].str.strip()
    court_cits_list.extend(chunk["citation"].tolist())
    court_texts_list.extend(chunk["text"].tolist())

print(f"  {len(court_cits_list)} court considerations loaded")
print("Building court TF-IDF (this takes ~3 min)...")
court_tfidf = TfidfVectorizer(max_features=100000, sublinear_tf=True,
                               analyzer="word", token_pattern=r"\S+")
court_mat = normalize(court_tfidf.fit_transform(court_texts_list), norm="l2")
print(f"  Court TF-IDF: {court_mat.shape}")

# ── 4. Harrier 编码器 ─────────────────────────────────────────────────────────
print("Loading Harrier...")
tok = AutoTokenizer.from_pretrained(str(HARRIER_PATH))
mod = AutoModel.from_pretrained(str(HARRIER_PATH),
                                torch_dtype=torch.bfloat16).to(DEVICE).eval()

# ── 5. 推理 ───────────────────────────────────────────────────────────────────
test = pd.read_csv(DATA_DIR / "test.csv")
preds = []

for _, row in tqdm(test.iterrows(), total=len(test), desc="Inference"):
    query = row["query"]

    # Dense (laws only)
    q_emb = encode(mod, tok, [query])
    sims  = (q_emb @ law_emb.T).squeeze(0)
    dense_top = sims.topk(DENSE_TOPK).indices.cpu().tolist()
    dense_ranked = [("law", i) for i in dense_top]

    # Sparse laws
    q_law = normalize(law_tfidf.transform([query]), norm="l2")
    law_scores = (q_law @ law_mat.T).toarray().squeeze(0)
    law_sparse_top = law_scores.argsort()[::-1][:SPARSE_TOPK].tolist()
    law_sparse_ranked = [("law", i) for i in law_sparse_top]

    # Sparse court
    q_court = normalize(court_tfidf.transform([query]), norm="l2")
    court_scores = (q_court @ court_mat.T).toarray().squeeze(0)
    court_sparse_top = court_scores.argsort()[::-1][:COURT_TOPK].tolist()
    court_sparse_ranked = [("court", i) for i in court_sparse_top]

    # RRF with type tag
    all_docs = list(set(dense_ranked + law_sparse_ranked + court_sparse_ranked))
    tag_scores = {}
    for rankings in [dense_ranked, law_sparse_ranked, court_sparse_ranked]:
        for rank, doc in enumerate(rankings):
            tag_scores[doc] = tag_scores.get(doc, 0.0) + 1.0 / (RRF_K + rank + 1)
    fused = sorted(tag_scores, key=tag_scores.get, reverse=True)[:FINAL_K]

    selected = []
    for (typ, idx) in fused:
        if typ == "law":
            selected.append(law_cits[idx])
        else:
            selected.append(court_cits_list[idx])

    preds.append(";".join(selected))

# ── 6. 保存 ───────────────────────────────────────────────────────────────────
sub = pd.DataFrame({"query_id": test["query_id"], "predicted_citations": preds})
out = INDEX_DIR / "submission_v2.csv"
sub.to_csv(str(out), index=False)
print(f"\nSaved → {out}")
print(sub.head())

avg_k = sum(len(p.split(";")) for p in preds) / len(preds)
with open(LOG_DIR / "05_inference_v2.md", "w") as f:
    f.write(f"""# Inference v2: laws+court hybrid
- Dense topK: {DENSE_TOPK}, Laws sparse: {SPARSE_TOPK}, Court sparse: {COURT_TOPK}
- Final K: {FINAL_K}, avg predicted: {avg_k:.1f}
""")
print(f"Avg citations/query: {avg_k:.1f}")
