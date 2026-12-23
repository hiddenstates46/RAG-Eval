import os, re, time
import chromadb
import cohere
from dotenv import load_dotenv
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

load_dotenv()
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
_client = chromadb.PersistentClient("./chromadb")
co = cohere.ClientV2(api_key=os.environ["COHERE_API_KEY"])
_bm25_cache = {}


def _tok(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def build_collection(chunks: list[Document], doc_id: str) -> chromadb.Collection:
    lib = _client.get_or_create_collection(doc_id)
    if lib.count() > 0:
        print(f"Collection '{doc_id}' already exists; NOT re-indexed.")
        return lib
    texts = [c.page_content for c in chunks]
    lib.add(documents=texts,
            embeddings=embed_model.encode(texts).tolist(),
            metadatas=[c.metadata for c in chunks],
            ids=[f"{doc_id}-{i}" for i in range(len(chunks))])
    return lib


def _bm25(lib):
    key = (lib.name, str(lib.id))
    if key not in _bm25_cache:
        data = lib.get()
        _bm25_cache[key] = (data["ids"], data["documents"], data["metadatas"],
                            BM25Okapi([_tok(d) for d in data["documents"]]))
    return _bm25_cache[key]


def candidates(query: str, doc_id: str, mode: str = "hybrid", n: int = 20) -> list[dict]:
    """mode: dense | bm25 | hybrid (reciprocal rank fusion)."""
    lib = _client.get_collection(doc_id)
    ids, docs, metas, bm25 = _bm25(lib)
    ranks = []
    if mode in ("dense", "hybrid"):
        q = embed_model.encode([query]).tolist()
        ranks.append(lib.query(query_embeddings=q, n_results=min(n, len(ids)))["ids"][0])
    if mode in ("bm25", "hybrid"):
        s = bm25.get_scores(_tok(query))
        ranks.append([ids[i] for i in sorted(range(len(ids)), key=lambda i: -s[i])[:n]])
    fused = {}
    for ranking in ranks:
        for r, cid in enumerate(ranking):
            fused[cid] = fused.get(cid, 0.0) + 1 / (60 + r + 1)
    pos = {cid: i for i, cid in enumerate(ids)}
    top = sorted(fused, key=fused.get, reverse=True)[:n]
    return [{"text": docs[pos[c]], "meta": metas[pos[c]]} for c in top]


def rerank(query: str, cands: list[dict], top_n: int) -> list[dict]:
    for attempt in range(6):
        try:
            res = co.rerank(model="rerank-v3.5", query=query,
                            documents=[c["text"] for c in cands],
                            top_n=min(top_n, len(cands)))
            return [cands[r.index] for r in res.results]
        except cohere.errors.TooManyRequestsError:
            if attempt == 5:
                raise
            time.sleep(15)


def retrieve(query: str, doc_id: str, k: int = 5) -> list[str]:
    return [c["text"] for c in rerank(query, candidates(query, doc_id), k)]


def collection_exists(doc_id: str) -> bool:
    try:
        _client.get_collection(doc_id)
        return True
    except Exception:
        return False
