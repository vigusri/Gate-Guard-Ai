import unittest

from config import CONFIG


class ConfigTests(unittest.TestCase):
    def test_threshold_defaults(self) -> None:
        self.assertGreaterEqual(CONFIG.similarity_threshold, 0.0)
        self.assertLessEqual(CONFIG.similarity_threshold, 1.0)

    def test_performance_defaults(self) -> None:
        self.assertEqual(CONFIG.frame_width, 640)
        self.assertEqual(CONFIG.frame_height, 480)
        self.assertEqual(CONFIG.process_every_n_frames, 2)
        self.assertEqual(CONFIG.max_faces, 3)


if __name__ == "__main__":
    unittest.main()
