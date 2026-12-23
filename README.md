# RAG: hybrid retrieval, reranking, NLI faithfulness check

## Run
    pip install -r requirements.txt
    cp .env.example .env            # add NEW keys
    python make_golden.py doc.pdf 150   # then hand-review golden.jsonl
    python evaluate.py retrieval doc.pdf
    python evaluate.py ablation doc.pdf
    python evaluate.py faithfulness

## Deploy
    python index_doc.py doc.pdf info    # index is baked into the image
    # create secrets openai-key, cohere-key, index-token in Secret Manager
    gcloud run deploy rag --source . --region asia-south1 --allow-unauthenticated \
      --memory 4Gi --cpu 2 --max-instances 1 \
      --set-secrets OPENAI_API_KEY=openai-key:latest,COHERE_API_KEY=cohere-key:latest,INDEX_TOKEN=index-token:latest
    python bench.py https://YOUR-URL

## Results
Paste the tables printed by evaluate.py and the bench.py line here.
