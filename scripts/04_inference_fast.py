"""
快速推理: Harrier dense (exact GPU) + TF-IDF sparse → RRF → submission.csv
不需要 reranker，直接出结果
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

HARRIER_PATH = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/models/harrier-swiss/stage2")
DATA_DIR     = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/Omnilex-Agentic-Retrieval-Competition-main/data")
INDEX_DIR    = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/data")
LOG_DIR      = Path("/home/gaoxueqing/2026/Competitions/LLMSwiss/log")
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

DENSE_TOPK = 100
BM25_TOPK  = 100
RRF_K      = 60
FINAL_K    = 5   # 每条query输出几个citation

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

# ── 加载索引 ──────────────────────────────────────────────────────────────────
print("Loading index...")
embeddings = torch.from_numpy(
    np.load(str(INDEX_DIR / "laws_embeddings.npy"))
).to(DEVICE)
with open(INDEX_DIR / "laws_citations.json", encoding="utf-8") as f:
    citations = json.load(f)
laws_texts = pd.read_csv(DATA_DIR / "laws_de.csv")["text"].str.strip().tolist()
print(f"  {embeddings.shape[0]} docs, dim={embeddings.shape[1]}")

# ── 加载模型 ──────────────────────────────────────────────────────────────────
print("Loading Harrier...")
tok = AutoTokenizer.from_pretrained(str(HARRIER_PATH))
mod = AutoModel.from_pretrained(str(HARRIER_PATH), torch_dtype=torch.bfloat16).to(DEVICE).eval()

# ── TF-IDF ────────────────────────────────────────────────────────────────────
print("Building TF-IDF...")
tfidf = TfidfVectorizer(max_features=50000, sublinear_tf=True,
                        analyzer="word", token_pattern=r"\S+")
laws_mat = normalize(tfidf.fit_transform(laws_texts), norm="l2")

# ── 推理 ──────────────────────────────────────────────────────────────────────
test = pd.read_csv(DATA_DIR / "test.csv")
preds = []
for _, row in test.iterrows():
    query = row["query"]

    # Dense
    q_emb = encode(mod, tok, [query])
    sims  = (q_emb @ embeddings.T).squeeze(0)
    dense_top = sims.topk(DENSE_TOPK).indices.cpu().tolist()

    # Sparse
    q_vec = normalize(tfidf.transform([query]), norm="l2")
    sparse_scores = (q_vec @ laws_mat.T).toarray().squeeze(0)
    sparse_top = sparse_scores.argsort()[::-1][:BM25_TOPK].tolist()

    # RRF
    fused = rrf([dense_top, sparse_top])[:FINAL_K]
    preds.append(";".join(citations[i] for i in fused))
    print(f"  {row['query_id']}: {preds[-1][:80]}...")

sub = pd.DataFrame({"query_id": test["query_id"], "predicted_citations": preds})
sub.to_csv(str(INDEX_DIR / "submission_fast.csv"), index=False)
print(f"\nSaved → {INDEX_DIR}/submission_fast.csv")
print(sub)

with open(LOG_DIR / "04_inference_fast.md", "w") as f:
    f.write(f"""# Fast Inference (no reranker)
- Dense topK: {DENSE_TOPK}, BM25 topK: {BM25_TOPK}, RRF K: {RRF_K}, Final K: {FINAL_K}
- Avg citations/query: {sum(len(p.split(";")) for p in preds)/len(preds):.1f}
""")
