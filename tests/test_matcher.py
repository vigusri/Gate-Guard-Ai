import unittest

import numpy as np

from src.matcher import best_match, cosine_similarity, is_authorized


class MatcherTests(unittest.TestCase):
    def test_cosine_similarity_identical(self) -> None:
        a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        score = cosine_similarity(a, a)
        self.assertAlmostEqual(score, 1.0, places=5)

    def test_best_match_selects_highest_score(self) -> None:
        query = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        known = {
            "alice": np.array([1.0, 0.0, 0.0], dtype=np.float32),
            "bob": np.array([0.0, 1.0, 0.0], dtype=np.float32),
        }
        name, score = best_match(query, known)
        self.assertEqual(name, "alice")
        self.assertGreater(score, 0.9)

    def test_is_authorized_threshold(self) -> None:
        self.assertTrue(is_authorized(0.50, 0.50))
        self.assertFalse(is_authorized(0.49, 0.50))


if __name__ == "__main__":
    unittest.main()
