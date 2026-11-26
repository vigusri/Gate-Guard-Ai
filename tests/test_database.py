import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.database import FaceEmbeddingStore


class DatabaseTests(unittest.TestCase):
    def test_save_and_load_embedding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = FaceEmbeddingStore(Path(tmp))
            emb = np.array([0.3, 0.4, 0.5], dtype=np.float32)

            out = store.save_embedding("Vignesh", emb)
            self.assertTrue(out.exists())

            loaded = store.load_embeddings()
            self.assertIn("vignesh", loaded)
            norm = float(np.linalg.norm(loaded["vignesh"]))
            self.assertAlmostEqual(norm, 1.0, places=5)

    def test_sanitize_name(self) -> None:
        cleaned = FaceEmbeddingStore._sanitize_name("Rokesh Kumar #1")
        self.assertEqual(cleaned, "rokesh_kumar_1")


if __name__ == "__main__":
    unittest.main()
