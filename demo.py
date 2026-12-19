"""Compare TextRank vs centroid summarisation with ROUGE.

Writes results.json with mean ROUGE-1/2/L and core-sentence recall
over synthetic documents, plus one worked example.
"""
import json
from collections import defaultdict
from pathlib import Path

from src.data import generate_documents
from src.summarize import rouge_all, summarize


def evaluate(method: str, docs, k: int = 3) -> dict:
    totals: dict[str, list[float]] = defaultdict(list)
    core_recall = []
    for doc in docs:
        chosen = summarize(doc.sentences, k=k, method=method)
        summary = " ".join(doc.sentences[i] for i in chosen)
        scores = rouge_all(summary, doc.reference_summary)
        for metric, vals in scores.items():
            totals[metric].append(vals["f1"])
        core_recall.append(
            len(set(chosen) & set(doc.core_indices)) / len(doc.core_indices))
    return {
        **{m: round(sum(v) / len(v), 4) for m, v in sorted(totals.items())},
        "core_sentence_recall": round(sum(core_recall) / len(core_recall), 4),
    }


def main() -> None:
    docs = generate_documents(n=80, seed=7)
    results = {
        "data": "synthetic topic documents; reference = the 3 core sentences",
        "n_documents": len(docs),
        "summary_sentences": 3,
        "textrank_rouge_f1": evaluate("textrank", docs),
        "centroid_rouge_f1": evaluate("centroid", docs),
    }
    doc = docs[0]
    chosen = summarize(doc.sentences, k=3, method="textrank")
    results["example"] = {
        "topic": doc.topic,
        "document": doc.sentences,
        "textrank_summary": [doc.sentences[i] for i in chosen],
        "reference_summary": doc.reference_summary,
    }
    Path("results.json").write_text(json.dumps(results, indent=2))
    print("TextRank :", results["textrank_rouge_f1"])
    print("Centroid :", results["centroid_rouge_f1"])
    print("\nExample TextRank summary:")
    for sentence in results["example"]["textrank_summary"]:
        print(" -", sentence)
    print("Wrote results.json")


if __name__ == "__main__":
    main()
