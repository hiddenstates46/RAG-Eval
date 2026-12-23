# RAG QA with hybrid retrieval, reranking and hallucination check
 
## Pipeline
1. **Ingest:** PyMuPDF reads the PDF; chunks of 500 characters, 50 overlap.
2. **Index:** `all-MiniLM-L6-v2` embeddings in ChromaDB.
3. **Retrieve:** dense + BM25 top 20, merged with reciprocal rank fusion.
4. **Rerank:** Cohere `rerank-v3.5`, top 5.
5. **Generate:** `gpt-4o-mini`, temperature 0, answers only from context.
6. **Check:** each answer sentence is tested against the chunks with `nli-deberta-v3-base`.
   Confidence = entailed sentences / total sentences
   (>= 0.6 grounded, >= 0.35 mostly grounded, else hallucinated).
7. **Serve:** FastAPI (`/index`, `/ask`), optional Streamlit UI.
 
## Setup
    pip install -r requirements.txt
    cp .env.example .env        # OPENAI_API_KEY, COHERE_API_KEY, INDEX_TOKEN
    python index_doc.py ML.pdf info
    uvicorn main:app --reload   # http://localhost:8000/docs
 
## Evaluation workflow
    python make_golden.py ML.pdf 150    # once; overwrites golden.jsonl
    python evaluate.py retrieval ML.pdf
    python evaluate.py ablation ML.pdf
    python eval_detector.py dump        # creates labels.csv
    python label.py                     # hand-label each sentence
    python eval_detector.py score
    python evaluate.py faithfulness
    python latency.py
 
## Results
 
### Retrieval
150 LLM-generated questions, each tied to a 200-character source passage.
A hit is a chunk from the same page covering at least half of that passage.
 
| Retriever | Rerank | recall@20 | hit@5 | MRR@20 |
|---|---|---|---|---|
| dense | no | 0.820 | 0.573 | 0.479 |
| dense | yes | 0.820 | 0.767 | 0.666 |
| BM25 | no | 0.800 | 0.693 | 0.540 |
| BM25 | yes | 0.800 | 0.773 | 0.673 |
| hybrid | no | 0.833 | 0.740 | 0.573 |
| **hybrid** | **yes** | **0.833** | **0.807** | **0.692** |
 
Hybrid + rerank scored highest. Its lead over dense-only is large; its lead over
dense + rerank or BM25 + rerank is small and may be noise.
 
### Chunking ablation (hybrid, no rerank)
 
| Chunk | Overlap | recall@20 | hit@5 | MRR@20 |
|---|---|---|---|---|
| 300 | 0 | 0.833 | 0.760 | 0.636 |
| 300 | 50 | 0.853 | 0.740 | 0.632 |
| 300 | 100 | 0.867 | 0.793 | 0.652 |
| 500 | 0 | 0.833 | 0.740 | 0.578 |
| 500 | 50 | 0.833 | 0.740 | 0.573 |
| 500 | 100 | 0.860 | 0.760 | 0.625 |
| 1000 | 0 | 0.853 | 0.753 | 0.612 |
| 1000 | 50 | 0.853 | 0.753 | 0.606 |
| 1000 | 100 | 0.867 | 0.747 | 0.598 |
 
300/100 leads on hit@5 and MRR, not yet confirmed with rerank. The app uses 500/50.
 
### Latency (local laptop, n=30)
 
| Stage | p50 (s) | p95 (s) |
|---|---|---|
| retrieve | 0.09 | 0.13 |
| rerank | 0.72 | 3.59 |
| LLM | 1.75 | 3.90 |
| NLI check | 5.65 | 18.91 |
| total, no check | 2.84 | 6.16 |
| total, with check | 8.88 | 23.26 |
 
The NLI check is the main bottleneck. p95 on 30 queries is a rough estimate.
 
### Pending
- Hallucination detector precision and recall
- Faithfulness score
- Deployed p95 latency and cost per 1k queries
 
## Limitations
- Questions are synthetic and from a single document.
- Answer correctness is not measured; the NLI check only tests support from context.
- Verdict thresholds are hand-picked.
 
## Deploy (Cloud Run)
Run `index_doc.py` first (the index is baked into the image) and create the secrets
`openai-key`, `cohere-key` and `index-token` in Secret Manager.
 
    gcloud run deploy rag --source . --region asia-south1 --allow-unauthenticated --memory 4Gi --cpu 2 --max-instances 1 --set-secrets "OPENAI_API_KEY=openai-key:latest,COHERE_API_KEY=cohere-key:latest,INDEX_TOKEN=index-token:latest"
    python bench.py https://YOUR-URL
