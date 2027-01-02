"""
Tests for the README override that keeps one-letter words (issue #262).

The default token pattern keeps words of two or more characters, so one-letter
Vietnamese words such as "ở" and "ý" are dropped. The README documents
token_pattern / splitter r"(?u)\\b\\w+\\b" as the override.
"""

import unicodedata
import unittest

import bm25s
from bm25s.tokenization import Tokenizer

ONE_LETTER_PATTERN = r"(?u)\b\w+\b"
CORPUS = [
    "Người lao động ở lại làm việc sau giờ.",
    "Người lao động có ý kiến về hợp đồng.",
]


class TestOneLetterWords(unittest.TestCase):
    def test_tokenize_with_override_keeps_one_letter_words(self):
        tokens = bm25s.tokenize(
            CORPUS,
            token_pattern=ONE_LETTER_PATTERN,
            stopwords=None,
            return_ids=False,
            show_progress=False,
        )
        self.assertIn("ở", tokens[0])
        self.assertIn("ý", tokens[1])

    def test_tokenizer_class_with_override_keeps_one_letter_words(self):
        tokenizer = Tokenizer(splitter=ONE_LETTER_PATTERN, stopwords=None)
        tokens = tokenizer.tokenize(CORPUS, return_as="string", show_progress=False)
        self.assertIn("ở", tokens[0])
        self.assertIn("ý", tokens[1])

    def test_one_letter_query_retrieves_the_matching_document(self):
        retriever = bm25s.BM25()
        retriever.index(
            bm25s.tokenize(
                CORPUS, token_pattern=ONE_LETTER_PATTERN, stopwords=None, show_progress=False
            ),
            show_progress=False,
        )
        query = bm25s.tokenize(
            ["ý"], token_pattern=ONE_LETTER_PATTERN, stopwords=None, show_progress=False
        )
        docs, scores = retriever.retrieve(query, k=2, show_progress=False)
        self.assertEqual(docs[0][0], 1)
        self.assertGreater(scores[0][0], 0)

    def test_nfd_text_needs_normalization(self):
        decomposed = unicodedata.normalize("NFD", "ở")
        raw = bm25s.tokenize(
            [decomposed], token_pattern=ONE_LETTER_PATTERN, stopwords=None,
            return_ids=False, show_progress=False,
        )[0]
        normalized = bm25s.tokenize(
            [unicodedata.normalize("NFC", decomposed)], token_pattern=ONE_LETTER_PATTERN,
            stopwords=None, return_ids=False, show_progress=False,
        )[0]
        self.assertEqual(raw, ["o"])
        self.assertNotEqual(raw, normalized)
        self.assertEqual(normalized, ["ở"])


if __name__ == "__main__":
    unittest.main()
