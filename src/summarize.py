"""Extractive summarisation: TextRank vs centroid, plus ROUGE.

TextRank builds a sentence-similarity graph (TF-IDF cosine) and ranks
sentences with PageRank power iteration, both implemented from
scratch with numpy.  The centroid baseline ranks sentences by cosine
similarity to the mean document vector.  ROUGE-1 / ROUGE-2 / ROUGE-L
are implemented directly (n-gram overlap and LCS dynamic programming).
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

STOPWORDS = set(
    "a an the and or of to in for on with as by at from is are was were be "
    "been it its this that these those over after before during into".split()
)
_TOKEN = re.compile(r"[a-z0-9]+")


MAX_SENTENCES = 500
MAX_SUMMARIZE_TOKENS = 50_000
MAX_ROUGE_TOKENS = 2_000


def _check_document(sentences: list[str]) -> None:
    """Bound the O(n^2) sentence graph / TF-IDF matrix before building it."""
    if len(sentences) > MAX_SENTENCES:
        raise ValueError(f"at most {MAX_SENTENCES} sentences are supported")
    if sum(len(tokenize(s)) for s in sentences) > MAX_SUMMARIZE_TOKENS:
        raise ValueError(f"at most {MAX_SUMMARIZE_TOKENS} tokens are supported")


def _check_rouge_tokens(cand: list[str], ref: list[str]) -> None:
    if len(cand) > MAX_ROUGE_TOKENS or len(ref) > MAX_ROUGE_TOKENS:
        raise ValueError(
            f"ROUGE inputs are capped at {MAX_ROUGE_TOKENS} tokens each")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS]


def tfidf_matrix(sentences: list[str]) -> np.ndarray:
    """Row-normalised TF-IDF matrix (sentences x vocabulary)."""
    _check_document(sentences)
    docs = [content_tokens(s) for s in sentences]
    vocab = sorted({t for d in docs for t in d})
    index = {t: i for i, t in enumerate(vocab)}
    n = len(docs)
    df = np.zeros(len(vocab))
    for d in docs:
        for t in set(d):
            df[index[t]] += 1
    idf = np.log((1 + n) / (1 + df)) + 1.0
    mat = np.zeros((n, len(vocab)))
    for row, d in enumerate(docs):
        for t, c in Counter(d).items():
            mat[row, index[t]] = (1 + math.log(c)) * idf[index[t]]
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def pagerank(similarity: np.ndarray, damping: float = 0.85,
             tol: float = 1e-8, max_iter: int = 200) -> np.ndarray:
    """PageRank power iteration on a symmetric similarity graph."""
    n = similarity.shape[0]
    if n == 0:
        return np.zeros(0)
    graph = similarity.copy()
    np.fill_diagonal(graph, 0.0)
    graph[graph < 0] = 0.0
    row_sums = graph.sum(axis=1, keepdims=True)
    # Dangling nodes link uniformly to everything.
    transition = np.where(row_sums > 0, graph / np.where(row_sums == 0, 1, row_sums),
                          1.0 / n)
    scores = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        new = (1 - damping) / n + damping * (transition.T @ scores)
        if np.abs(new - scores).sum() < tol:
            scores = new
            break
        scores = new
    return scores


def textrank_scores(sentences: list[str]) -> np.ndarray:
    mat = tfidf_matrix(sentences)
    return pagerank(mat @ mat.T)


def centroid_scores(sentences: list[str]) -> np.ndarray:
    mat = tfidf_matrix(sentences)
    centroid = mat.mean(axis=0)
    norm = np.linalg.norm(centroid)
    if norm == 0:
        return np.zeros(len(sentences))
    return mat @ (centroid / norm)


def summarize(sentences: list[str], k: int = 3, method: str = "textrank") -> list[int]:
    """Return indices of the top-k sentences, in document order."""
    _check_document(sentences)
    if isinstance(k, bool) or not isinstance(k, int):
        raise ValueError("k must be an integer")
    k = max(1, k)
    if k >= len(sentences):
        return list(range(len(sentences)))
    scores = textrank_scores(sentences) if method == "textrank" else centroid_scores(sentences)
    top = np.argsort(-scores)[:k]
    return sorted(int(i) for i in top)


# ---------------------------------------------------------------- ROUGE
def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def _f1(overlap: float, cand_total: float, ref_total: float) -> dict:
    p = overlap / cand_total if cand_total else 0.0
    r = overlap / ref_total if ref_total else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}


def rouge_n(candidate: str, reference: str, n: int) -> dict:
    cand_tokens, ref_tokens = tokenize(candidate), tokenize(reference)
    _check_rouge_tokens(cand_tokens, ref_tokens)
    cand, ref = _ngrams(cand_tokens, n), _ngrams(ref_tokens, n)
    overlap = sum((cand & ref).values())
    return _f1(overlap, sum(cand.values()), sum(ref.values()))


def _lcs_length(a: list[str], b: list[str]) -> int:
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, start=1):
            cur = dp[j]
            dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def rouge_l(candidate: str, reference: str) -> dict:
    cand, ref = tokenize(candidate), tokenize(reference)
    # LCS dynamic programming is O(len(cand) * len(ref)); cap both sides.
    _check_rouge_tokens(cand, ref)
    return _f1(_lcs_length(cand, ref), len(cand), len(ref))


def rouge_all(candidate: str, reference: str) -> dict:
    return {"rouge1": rouge_n(candidate, reference, 1),
            "rouge2": rouge_n(candidate, reference, 2),
            "rougeL": rouge_l(candidate, reference)}
