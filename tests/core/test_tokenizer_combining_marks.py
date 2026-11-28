"""
Tests that the default token pattern keeps combining marks inside words (issue #220).

Python's `\\w` does not match combining marks, such as Arabic harakat or the vowel signs and viramas
of Indic scripts. With the old default r"(?u)\\b\\w\\w+\\b", words in these scripts were cut into
fragments, and fragments shorter than two characters were dropped.
"""

import re
import unittest

import numpy as np

import bm25s
from bm25s.tokenization import DEFAULT_TOKEN_PATTERN, Tokenizer

OLD_DEFAULT_TOKEN_PATTERN = r"(?u)\b\w\w+\b"


def _tokens(text):
    return bm25s.tokenize(text, stopwords=None, return_ids=False, show_progress=False)[0]


class TestCombiningMarks(unittest.TestCase):
    def test_voweled_arabic_word_is_kept(self):
        # The example from issue #220: "كَتَبَ" used to vanish from the vocabulary.
        tokenized = bm25s.tokenize(["كَتَبَ الطالب الدرس"], stopwords=None, show_progress=False)
        self.assertEqual(set(tokenized.vocab), {"كَتَبَ", "الطالب", "الدرس"})

    def test_indic_words_are_kept_whole(self):
        # Sinhala "ජනාධිපතිවරයා" used to become "ජන", "පත", "වරය".
        self.assertEqual(
            _tokens("ජනාධිපතිවරයා පාර්ලිමේන්තුවට ගියේය."),
            ["ජනාධිපතිවරයා", "පාර්ලිමේන්තුවට", "ගියේය"],
        )
        self.assertEqual(_tokens("தமிழ் மொழி அழகானது"), ["தமிழ்", "மொழி", "அழகானது"])
        self.assertEqual(_tokens("বাংলা ভাষা"), ["বাংলা", "ভাষা"])

    def test_two_character_words_with_a_vowel_sign_are_kept(self):
        # "है" and "की" are one letter plus a vowel sign. The danda (।, ॥) is punctuation, so it
        # still separates words.
        self.assertEqual(
            _tokens("भारत की राजधानी नई दिल्ली है। ठीक है॥"),
            ["भारत", "की", "राजधानी", "नई", "दिल्ली", "है", "ठीक", "है"],
        )

    def test_zero_width_joiner_inside_a_word(self):
        # Sinhala "ශ්‍රී" contains a zero-width joiner. A joiner on its own is not a token.
        self.assertEqual(_tokens("ශ්‍රී ලංකාව"), ["ශ්‍රී", "ලංකාව"])
        self.assertEqual(_tokens("ab ‍ cd"), ["ab", "cd"])

    def test_decomposed_latin_and_lone_marks(self):
        self.assertEqual(_tokens("café au lait"), ["café", "au", "lait"])
        # A combining mark with no base character is not a token on its own.
        self.assertEqual(_tokens("ab ́́ cd"), ["ab", "cd"])

    def test_tokenizer_class_uses_the_same_default(self):
        tokenizer = Tokenizer(stopwords=None)
        tokens = tokenizer.tokenize(["தமிழ் மொழி"], return_as="string", show_progress=False)
        self.assertEqual(tokens, [["தமிழ்", "மொழி"]])

    def test_same_tokens_as_before_for_text_without_marks(self):
        old = re.compile(OLD_DEFAULT_TOKEN_PATTERN)
        new = re.compile(DEFAULT_TOKEN_PATTERN)
        texts = [
            "The quick brown fox jumps over the lazy dog, again and again!",
            "snake_case words, numbers like 3.14 and 2024, and a single letter x.",
            "Ünïcödé façade naïve résumé déjà vu",
            "Ελληνικά και русский язык",
            "日本語のテキストと中文文本",
            "a b c 1 2 3 __ -- ''",
            "",
        ]
        for text in texts:
            with self.subTest(text=text):
                self.assertEqual(new.findall(text.lower()), old.findall(text.lower()))

    def test_tamil_query_only_matches_the_document_with_the_word(self):
        # With words cut into fragments, the query "தமிழ்" (Tamil) also matched "தம்பி" (younger
        # brother), because both were reduced to the fragment "தம".
        corpus = [
            "தமிழ் மொழி இலங்கையில் பேசப்படுகிறது",
            "தம்பி மழையில் நனைந்தான்",
            "அவன் மிகவும் மகிழ்ச்சியாக இருந்தான்",
        ]
        retriever = bm25s.BM25()
        retriever.index(bm25s.tokenize(corpus, stopwords=None, show_progress=False), show_progress=False)
        query = bm25s.tokenize("தமிழ்", stopwords=None, show_progress=False)
        results, scores = retriever.retrieve(query, k=3, show_progress=False)
        matched = [int(doc) for doc, score in zip(results[0], scores[0]) if score > 0]
        self.assertEqual(matched, [0])


if __name__ == "__main__":
    unittest.main()
