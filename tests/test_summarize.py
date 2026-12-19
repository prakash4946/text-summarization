import unittest

import numpy as np

from src.data import generate_documents
from src.summarize import (centroid_scores, pagerank, rouge_all, rouge_l,
                           rouge_n, summarize, textrank_scores)


class TestRouge(unittest.TestCase):
    def test_identical_text_scores_one(self):
        scores = rouge_all("the cat sat", "the cat sat")
        for vals in scores.values():
            self.assertEqual(vals["f1"], 1.0)

    def test_no_overlap_scores_zero(self):
        self.assertEqual(rouge_n("alpha beta", "gamma delta", 1)["f1"], 0.0)

    def test_rouge_l_lcs(self):
        # LCS of [a b c d] and [a c d] is 3.
        scores = rouge_l("a b c d", "a c d")
        self.assertAlmostEqual(scores["recall"], 1.0)
        self.assertAlmostEqual(scores["precision"], 0.75)


class TestSummarize(unittest.TestCase):
    def test_pagerank_sums_to_one(self):
        sim = np.array([[1.0, 0.5, 0.0], [0.5, 1.0, 0.5], [0.0, 0.5, 1.0]])
        scores = pagerank(sim)
        self.assertAlmostEqual(float(scores.sum()), 1.0, places=6)
        self.assertGreater(scores[1], scores[0])  # middle node most central

    def test_summarize_returns_k_in_order(self):
        doc = generate_documents(1)[0]
        for method in ("textrank", "centroid"):
            chosen = summarize(doc.sentences, k=3, method=method)
            self.assertEqual(len(chosen), 3)
            self.assertEqual(chosen, sorted(chosen))

    def test_scores_shape(self):
        doc = generate_documents(1)[0]
        self.assertEqual(len(textrank_scores(doc.sentences)), len(doc.sentences))
        self.assertEqual(len(centroid_scores(doc.sentences)), len(doc.sentences))

    def test_documents_have_core_sentences(self):
        for doc in generate_documents(10):
            self.assertEqual(len(doc.core_indices), 3)
            self.assertTrue(doc.reference_summary)


if __name__ == "__main__":
    unittest.main()
