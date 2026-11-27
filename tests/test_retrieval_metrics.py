import unittest
from rag_evaluator import hit_rate_at_k, reciprocal_rank


class TestRetrievalMetrics(unittest.TestCase):
    def test_hit_rate_within_top_k(self):
        result = hit_rate_at_k(["d1", "d2", "d3"], ["d2"], k=2)
        self.assertEqual(result, 1)
        self.assertIs(type(result), int)

    def test_hit_rate_outside_top_k(self):
        result = hit_rate_at_k(["d1", "d2", "d3", "d4"], ["d4"], k=3)
        self.assertEqual(result, 0)
        self.assertIs(type(result), int)

    def test_hit_rate_no_relevant_docs(self):
        result = hit_rate_at_k(["d1", "d2", "d3"], ["d9"], k=5)
        self.assertEqual(result, 0)
        self.assertIs(type(result), int)

    def test_reciprocal_rank_first_item(self):
        result = reciprocal_rank(["d1", "d2", "d3"], ["d1"])
        self.assertEqual(result, 1.0)
        self.assertIsInstance(result, float)

    def test_reciprocal_rank_third_item(self):
        result = reciprocal_rank(["d1", "d2", "d3", "d4"], ["d3"])
        self.assertAlmostEqual(result, 1.0 / 3.0)

    def test_reciprocal_rank_no_relevant_items(self):
        result = reciprocal_rank(["d1", "d2", "d3"], ["d9"])
        self.assertEqual(result, 0.0)
        self.assertIsInstance(result, float)


if __name__ == "__main__":
    unittest.main()
