import time, numpy as np, faiss
from huggingface_hub import hf_hub_download as d
r = "shashwatsrv/unsplash-search-index"
emb = np.load(d(r, "embeddings_25k.npy", repo_type="dataset")).astype("float32")
hnsw = faiss.read_index(d(r, "index_hnsw_25k.faiss", repo_type="dataset"))
flat = faiss.IndexFlatL2(emb.shape[1]); flat.add(emb)

from models.embedder import embed_text
texts = ["a dog on a beach", "city at night", "coffee and a book", "snowy mountains", "red car"] * 20
Q = np.stack([embed_text(t) for t in texts[:5]])
Q = np.vstack([Q, emb[np.random.default_rng(0).choice(len(emb), 995, replace=False)]])

_, gt = flat.search(Q, 10); _, hn = hnsw.search(Q, 10)
print("recall@10:", np.mean([len(set(a) & set(b)) / 10 for a, b in zip(gt, hn)]))

def med(idx):
    ts = []
    for q in Q:
        t = time.perf_counter(); idx.search(q[None], 10); ts.append(time.perf_counter() - t)
    return np.median(ts) * 1000
print(f"search ms  HNSW {med(hnsw):.3f}  Flat {med(flat):.3f}")

ts = []
for t in texts:
    s = time.perf_counter(); hnsw.search(embed_text(t)[None], 10); ts.append(time.perf_counter() - s)
print(f"end-to-end text query median ms: {np.median(ts) * 1000:.1f}")
