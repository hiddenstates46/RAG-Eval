FROM python:3.11-slim
WORKDIR /app
ENV HF_HOME=/app/hf NLTK_DATA=/app/nltk
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('all-MiniLM-L6-v2'); \
from transformers import pipeline; pipeline('text-classification', model='cross-encoder/nli-deberta-v3-base'); \
import nltk; nltk.download('punkt_tab', download_dir='/app/nltk')"
COPY . .
CMD exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080}
