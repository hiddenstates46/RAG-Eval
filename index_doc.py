"""python index_doc.py doc.pdf [collection]"""
import sys
from embedder import build_collection
from loader import chunk_text, load_pdf

name = sys.argv[2] if len(sys.argv) > 2 else "info"
build_collection(chunk_text(load_pdf(sys.argv[1])), name)
