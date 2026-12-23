import re
import nltk
from dataclasses import dataclass
from nltk.tokenize import sent_tokenize
from transformers import pipeline

nltk.download("punkt_tab", quiet=True)

_nli = None


def _get_nli_pipeline():
    global _nli
    if _nli is None:
        _nli = pipeline("text-classification", model="cross-encoder/nli-deberta-v3-base")
    return _nli


@dataclass
class HallucinationReport:
    confidence: float
    verdict: str
    sentence_labels: list[dict]
    flagged: list[str]


def _clean_sentence(text: str) -> str:
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"\*(.*?)\*", r"\1", text)
    text = re.sub(r"^\d+\.\s*", "", text)
    return text.strip()


def _get_verdict(score: float) -> str:
    if score >= 0.6:
        return "grounded"
    elif score >= 0.35:
        return "mostly_grounded"
    return "hallucinated"


def score_answer(answer: str, retrieved_chunks: list[str]) -> HallucinationReport:
    lines = [line.strip() for line in answer.split("\n") if line.strip()]
    sentences = []
    for line in lines:
        sentences.extend(sent_tokenize(line))
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]

    flagged, per_sentence = [], []
    entailed_count = 0

    nli = _get_nli_pipeline()
    for sentence in sentences:
        clean = _clean_sentence(sentence)
        # premise = chunk, hypothesis = sentence, passed as a real pair
        results = nli([{"text": c, "text_pair": clean} for c in retrieved_chunks],
                      truncation=True, max_length=512)
        best = {}
        for r in results:
            label = r["label"].upper()
            best[label] = max(best.get(label, 0.0), r["score"])

        if "ENTAILMENT" in best:
            label = "ENTAILMENT"
            entailed_count += 1
        elif best.get("CONTRADICTION", 0.0) > 0.9:
            label = "CONTRADICTION"
        else:
            label = "NEUTRAL"
        if label != "ENTAILMENT":
            flagged.append(sentence)  # unsupported or contradicted

        per_sentence.append({"sentence": sentence, "label": label,
                             "score": round(best.get(label, 0.0), 3)})

    confidence = round(entailed_count / len(sentences), 3) if sentences else 0.0
    return HallucinationReport(
        confidence=confidence,
        verdict=_get_verdict(confidence),
        sentence_labels=per_sentence,
        flagged=flagged,
    )
