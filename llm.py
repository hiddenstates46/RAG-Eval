from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()  # reads OPENAI_API_KEY

_SYSTEM = """You are a document assistant.
Answer ONLY using the context provided below.
If the answer is not in the context, say exactly:
'This information is not present in the document.'
Do not use outside knowledge under any circumstances."""

model = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)


def generate(question: str, chunks: list[str]) -> tuple[str, dict]:
    context = "\n\n---\n\n".join(chunks)
    r = model.invoke([
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ])
    return r.content, dict(r.usage_metadata or {})


def generate_answer(question: str, chunks: list[str]) -> str:
    return generate(question, chunks)[0]
