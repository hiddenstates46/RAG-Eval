import os
import tempfile
from pathlib import Path

import streamlit as st

from embedder import build_collection, collection_exists
from loader import chunk_text, load_pdf
from pipeline import qa_score, rag_answer

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(page_title="RAG QA Streamlit", layout="wide")

st.title("RAG QA — Streamlit UI")
st.markdown("Use this interface to index a PDF and ask questions against the indexed collection.")

with st.expander("Instructions", expanded=True):
    st.markdown(
        """
        1. Upload a PDF and choose a collection name.
        2. Click `Index PDF` to add it to the local ChromaDB collection.
        3. Ask a question and optionally enable hallucination checking.
        """
    )

collection_name = st.text_input("Collection name", value="info")

uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

index_col, ask_col = st.columns(2)

with index_col:
    st.subheader("Index document")
    if uploaded_file is not None:
        st.write(f"Selected file: **{uploaded_file.name}**")

    if st.button("Index PDF"):
        if uploaded_file is None:
            st.warning("Please upload a PDF to index.")
        else:
            with st.spinner("Indexing PDF and building collection..."):
                tmp_path = None
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp_path = tmp.name
                        tmp.write(uploaded_file.read())
                        tmp.flush()
                    pages = load_pdf(tmp_path)
                    chunks = chunk_text(pages)
                    build_collection(chunks, collection_name)
                    st.success(f"Collection '{collection_name}' is ready.")
                    st.write(f"Pages loaded: {len(pages)}")
                    st.write(f"Chunks indexed: {len(chunks)}")
                except Exception as exc:
                    st.error(f"Indexing failed: {exc}")
                finally:
                    if tmp_path and os.path.exists(tmp_path):
                        os.unlink(tmp_path)

with ask_col:
    st.subheader("Ask a question")
    question = st.text_area("Question", height=140)
    hallucination_check = st.checkbox("Run hallucination check", value=True)

    if st.button("Ask"):
        if not question.strip():
            st.warning("Please enter a question.")
        elif not collection_exists(collection_name):
            st.error(f"Collection '{collection_name}' not found. Index a PDF first.")
        else:
            with st.spinner("Retrieving answer..."):
                try:
                    if hallucination_check:
                        result = qa_score(question, collection_name)
                    else:
                        result = {
                            "answer": rag_answer(question, collection_name),
                            "confidence": None,
                            "verdict": None,
                            "flagged_sentences": None,
                        }

                    st.markdown("### Answer")
                    st.write(result["answer"])

                    if result.get("confidence") is not None:
                        st.markdown("### Hallucination report")
                        st.metric("Confidence", result["confidence"])
                        st.markdown(f"**Verdict:** {result.get('verdict')}" if result.get("verdict") else "")
                        flagged = result.get("flagged_sentences") or []
                        if flagged:
                            st.markdown("#### Flagged sentences")
                            for sentence in flagged:
                                st.write(f"- {sentence}")
                        else:
                            st.info("No flagged sentences detected.")
                except Exception as exc:
                    st.error(f"Unable to answer question: {exc}")
