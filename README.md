# Extractive Text Summarization: TextRank vs Centroid

Extractive summarisation implemented from scratch with numpy:
TextRank (sentence-similarity graph + PageRank) compared against a
centroid baseline, scored with ROUGE-1/2/L implemented from scratch.

## Problem

Select the k most important sentences of a document as its summary,
and measure summary quality against a reference with ROUGE.

## Approach

- **Synthetic documents** (`src/data.py`): each document is about one
  topic (solar, ocean, rail, vaccines). Three *core* sentences carry
  the main facts and form the reference summary; the rest are
  off-topic distractors, on-topic details, and generic filler,
  shuffled. Synthetic by design, so the "right" sentences are known.
- **TextRank** (`src/summarize.py`): TF-IDF sentence vectors, cosine
  similarity graph, PageRank power iteration (damping 0.85), top-k
  sentences in document order.
- **Centroid baseline**: rank sentences by cosine similarity to the
  mean document TF-IDF vector.
- **ROUGE from scratch**: ROUGE-1/2 via n-gram overlap counts,
  ROUGE-L via longest-common-subsequence dynamic programming.

## How to run

```bash
pip install -r requirements.txt
python3 demo.py                   # compares methods, writes results.json
python3 -m unittest discover -s tests
```

## Actual results (from `demo.py`, 80 documents, 3-sentence summaries)

| Method | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | Core-sentence recall |
|---|---|---|---|---|
| TextRank | 0.680 | 0.628 | 0.522 | 0.667 |
| Centroid | **0.820** | **0.775** | **0.620** | **0.817** |

The centroid baseline beats TextRank on this corpus. That is a real
and instructive result: with short documents and strong topical
vocabulary, similarity-to-centroid directly rewards on-topic core
sentences, while graph centrality also rewards detail/distractor
sentences that happen to share words with many others. TextRank's
advantage typically appears on longer, more redundant documents.
An example summary and full numbers are in `results.json`.

## Limitations

- Synthetic documents with a known core set; ROUGE against an
  extractive reference favours extractive methods by construction.
- No abstractive generation, no redundancy control (MMR), no
  position/length features, English stopword list only.
- Results would likely differ on real news corpora (CNN/DailyMail).
